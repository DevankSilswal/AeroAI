#!/usr/bin/env bash
# Run every security scanner and write the reports to reports/security/.
#   SAST            bandit      Python source (src, scripts)
#   dependencies    pip-audit   known CVEs in installed packages
#   secrets         gitleaks    leaked keys in the working tree and git history
#   filesystem      trivy fs    CVEs, secrets and Dockerfile/compose misconfigurations
#   image           trivy image only when IMAGE=<name> is set (e.g. IMAGE=aqi-ai-project-api)
# A scanner that is not installed is reported as SKIPPED and makes the script exit 2, so a
# partial scan can never look like a clean one. Set ALLOW_SKIP=1 to accept that.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=reports/security
mkdir -p "$OUT"
failed=0
skipped=0
declare -a summary

run() {  # run <label> <binary> <command...>
  local label=$1 bin=$2
  shift 2
  if ! command -v "$bin" >/dev/null 2>&1; then
    summary+=("SKIPPED  $label  ($bin not installed)")
    skipped=1
    return
  fi
  if "$@" >"$OUT/$label.txt" 2>&1; then
    summary+=("PASS     $label")
  else
    summary+=("FAIL     $label  -> $OUT/$label.txt")
    failed=1
  fi
}

run bandit      bandit      bandit -r src scripts -ll
run pip-audit   pip-audit   pip-audit --skip-editable
run gitleaks    gitleaks    gitleaks detect --source . --config .gitleaks.toml --no-banner --redact
run trivy-fs    trivy       trivy fs --scanners vuln,secret,misconfig --severity HIGH,CRITICAL \
                                     --ignore-unfixed --exit-code 1 \
                                     --skip-dirs .venv,venv,data,models,reports,mlruns .
if [ -n "${IMAGE:-}" ]; then
  run trivy-image trivy     trivy image --severity HIGH,CRITICAL --ignore-unfixed --exit-code 1 "$IMAGE"
fi

echo
echo "Security scan summary (reports in $OUT/)"
printf '  %s\n' "${summary[@]}"
if [ "$failed" -ne 0 ]; then exit 1; fi
if [ "$skipped" -ne 0 ] && [ "${ALLOW_SKIP:-0}" != "1" ]; then
  echo "Some scanners were skipped: install them (brew install gitleaks trivy) or set ALLOW_SKIP=1."
  exit 2
fi
