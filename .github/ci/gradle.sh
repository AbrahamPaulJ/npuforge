#!/usr/bin/env bash
# Run ./gradlew with the given arguments for app-tests.yml, its output in $RUNNER_TEMP/gradle.log as well as the log.
#
# (From nightmare-mobile's app-tests, without its Robolectric case.) ⚠ Maven Central now and then refuses a cold
# runner's downloads (HTTP 429). Such a run is run once more after a minute, and only when the download is the one thing
# wrong: never after a compile error or a failed test, or a second try could turn a flaky test green.
set -uo pipefail
log="$RUNNER_TEMP/gradle.log"

only_a_download_failed() {
    grep -q 'Compilation error' "$log" && return 1
    grep -q 'There were failing tests' "$log" && return 1
    grep -qE 'Received status code (429|5[0-9][0-9])|Could not (GET|HEAD|download) |Read timed out|Connection reset' "$log"
}

for attempt in 1 2; do
    bash ./gradlew --console=plain --continue "$@" 2>&1 | tee "$log"
    code=${PIPESTATUS[0]}
    [ "$code" = 0 ] && exit 0
    if [ $attempt = 1 ] && only_a_download_failed; then
        echo "::warning::A dependency download failed (see above); running Gradle once more in 60 s"
        sleep 60
        continue
    fi
    exit "$code"
done
