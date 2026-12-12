#!/usr/bin/env bash
# =============================================================================
# Configures the Jenkins installed by scripts/setup_vm.sh (run once, on the VM):
#   * plugins: git, github, credentials-binding (+ their dependencies)
#   * an admin user (its password is kept in ~/jenkins-admin-password.txt)
#   * Authorization: "Logged-in users can do anything" + "Allow anonymous read access"
#   * the Jenkins URL; the setup wizard is skipped
#   * the jobs in jenkins/jobs/*.xml (pipeline, bootstrap, benchmark)
# The two credentials (kaggle-api, dockerhub) are entered by hand in the web UI,
# so that no secret ever passes through a script, a terminal or a file.
#
# Usage:  PUBLIC_URL=http://<vm-ip>:8080/ bash jenkins/configure_jenkins.sh
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

J="http://localhost:8080"
PUBLIC_URL="${PUBLIC_URL:?set PUBLIC_URL=http://<vm-ip>:8080/}"
ADMIN_USER="${ADMIN_USER:-asma}"
PASS_FILE="$HOME/jenkins-admin-password.txt"
CLI_JAR="$HOME/jenkins-cli.jar"
REPO="$(git -C .. remote get-url origin)"
REPO_WEB="${REPO%.git}"
AUTH_FILE="$(mktemp)"; chmod 600 "$AUTH_FILE"
trap 'rm -f "$AUTH_FILE"' EXIT

wait_up() {
  for _ in $(seq 1 120); do
    [ "$(curl -s -o /dev/null -w '%{http_code}' "$J/login" || true)" = 200 ] && return 0
    sleep 3
  done
  echo "ERROR: Jenkins did not come up"; exit 1
}
cli() { java -jar "$CLI_JAR" -s "$J/" -http -auth "@$AUTH_FILE" "$@"; }   # -http: websocket needs the URL set

if [ ! -s "$PASS_FILE" ]; then
  (umask 077; head -c 64 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 20 > "$PASS_FILE")
fi
ADMIN_PASS="$(cat "$PASS_FILE")"

echo "== waiting for Jenkins"
wait_up
curl -fsS -o "$CLI_JAR" "$J/jnlpJars/jenkins-cli.jar"

login() {   # use our admin if it exists already, else the setup wizard's "admin"
  local init
  printf '%s:%s' "$ADMIN_USER" "$ADMIN_PASS" > "$AUTH_FILE"
  if cli who-am-i 2>/dev/null | grep -q "Authenticated as: $ADMIN_USER"; then return 0; fi
  init="$(sudo cat /var/lib/jenkins/secrets/initialAdminPassword 2>/dev/null || true)"
  printf 'admin:%s' "$init" > "$AUTH_FILE"
  if cli who-am-i 2>/dev/null | grep -q "Authenticated as: admin"; then return 0; fi
  echo "ERROR: cannot log in to the Jenkins CLI"; exit 1
}
login

echo "== plugins"
cli groovy = <<'EOF'
import jenkins.model.Jenkins
def j = Jenkins.get()
def wanted = ["git", "github", "credentials-binding"]
def missing = wanted.findAll { j.pluginManager.getPlugin(it) == null }
if (!missing) { println "   plugins already installed"; return }
j.updateCenter.updateAllSites()
def futures = missing.collect { name ->
  def p = j.updateCenter.getPlugin(name)
  if (p == null) throw new IllegalStateException("not in the update center: " + name)
  p.deploy(true)
}
futures.each { f -> def r = f.get(); println "   " + r.name + ": " + r.status.getClass().simpleName }
EOF

echo "== skip the setup wizard and restart Jenkins"
sudo mkdir -p /etc/systemd/system/jenkins.service.d
printf '[Service]\nEnvironment="JAVA_OPTS=-Djava.awt.headless=true -Djenkins.install.runSetupWizard=false"\n' \
  | sudo tee /etc/systemd/system/jenkins.service.d/override.conf >/dev/null
sudo systemctl daemon-reload
sudo systemctl restart jenkins
wait_up
login

echo "== admin user, authorization, Jenkins URL"
SEC="$(mktemp)"; chmod 600 "$SEC"
cat > "$SEC" <<EOF
import jenkins.model.*
import jenkins.install.*
import hudson.security.*
def j = Jenkins.get()
def realm = j.securityRealm
if (!(realm instanceof HudsonPrivateSecurityRealm)) {
  realm = new HudsonPrivateSecurityRealm(false)
  j.securityRealm = realm
}
if (hudson.model.User.getById("${ADMIN_USER}", false) == null) {
  realm.createAccount("${ADMIN_USER}", "${ADMIN_PASS}")
  println "   created user ${ADMIN_USER}"
}
def s = new FullControlOnceLoggedInAuthorizationStrategy()
s.allowAnonymousRead = true
j.authorizationStrategy = s
def loc = JenkinsLocationConfiguration.get()
loc.url = "${PUBLIC_URL}"
loc.save()
if (!j.installState.isSetupComplete()) { j.installState = InstallState.INITIAL_SETUP_COMPLETED }
InstallUtil.saveLastExecVersion()
j.save()
println "   authorization: logged-in users can do anything, anonymous read = " + s.allowAnonymousRead
EOF
cli groovy = < "$SEC"
rm -f "$SEC"
printf '%s:%s' "$ADMIN_USER" "$ADMIN_PASS" > "$AUTH_FILE"

echo "== jobs"
for f in jobs/*.xml; do
  name="$(basename "$f" .xml)"
  sed -e "s#__REPO_WEB__#$REPO_WEB#g" -e "s#__REPO__#$REPO#g" "$f" > "$HOME/.job.xml"
  if cli get-job "$name" >/dev/null 2>&1; then
    cli update-job "$name" < "$HOME/.job.xml"; echo "   updated $name"
  else
    cli create-job "$name" < "$HOME/.job.xml"; echo "   created $name"
  fi
done
rm -f "$HOME/.job.xml"

echo "== check"
cli groovy = <<'EOF'
def ids = com.cloudbees.plugins.credentials.SystemCredentialsProvider.getInstance().credentials.collect { it.id }
println "   credentials present: " + ids + ", still missing: " + (["kaggle-api", "dockerhub"] - ids)
EOF
echo "   anonymous read of the job page: HTTP $(curl -s -o /dev/null -w '%{http_code}' "$J/job/pdc-a2-fa23-bcs-021/")"
echo
echo "Jenkins is configured: $PUBLIC_URL  (user: $ADMIN_USER, password in $PASS_FILE)"
