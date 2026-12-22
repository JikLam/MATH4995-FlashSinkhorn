set -eu
curl -fLsS --retry 2 -C - 'https://archive.ics.uci.edu/static/public/339/taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015.zip' -o porto.zip
unzip -l porto.zip
shasum -a 256 porto.zip > archive.sha256
