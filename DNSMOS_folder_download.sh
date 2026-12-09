TARGET_DIR=/workspace/Sougata/InstructIndicTTSEval/model/DNSMOS/
TEMP_REPO="$(mktemp -d)"

git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/microsoft/DNS-Challenge.git \
  "$TEMP_REPO"

git -C "$TEMP_REPO" sparse-checkout set DNSMOS/DNSMOS

mkdir -p "$TARGET_DIR"

cp -a \
  "$TEMP_REPO/DNSMOS/DNSMOS/." \
  "$TARGET_DIR/"