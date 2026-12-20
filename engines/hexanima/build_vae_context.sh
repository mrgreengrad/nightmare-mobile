#!/bin/bash
# MOSS-Image's FLUX.2 small decoder as an fp16 QNN context binary for Hexagon v69 (Snapdragon 8 Gen 1, SM8450, soc_model 36).
#   build_vae_context.sh QAIRT_ROOT VAE_DIR WORKDIR [T] [VTCM_MB] [SOC_MODEL] [QUANT]
# QAIRT_ROOT = an unpacked SDK (bin/x86_64-linux-clang, lib/x86_64-linux-clang, lib/python); VAE_DIR = config.json +
# diffusion_pytorch_model.safetensors; T = latent tile height (64 = a 512x512 px tile, the default).
# Defaults are HexAnima's: fp16 DLC, vtcm_mb 8, soc_model 36, O 3, fp16_relaxed_precision, burst.
# For fp16-less SoCs (SM7475 / 7+ Gen 2) the Anima decoder recipe works here too: VTCM_MB=4, SOC_MODEL=0,
# QUANT=w8a16 (int8 weights / int16 acts + preserve_io_datatype so vaetile's fp32 I/O memcpy still works).
# Output: WORKDIR/vae_<8T>x<8T>.bin (+ .dlc, the ONNX, the reference tensors, info).
set -euo pipefail
Q=$1; V=$2; W=$3; T=${4:-64}; VTCM=${5:-8}; SOC=${6:-36}; QUANT=${7:-}
HERE=$(cd "$(dirname "$0")" && pwd)
PX=$((T * 8)); N=vae_${PX}x${PX}
mkdir -p "$W"; cd "$W"
set +u; source "$Q/bin/envsetup.sh" >/dev/null; set -u
export QNN_SDK_ROOT=$Q
LIB=$Q/lib/x86_64-linux-clang

echo "::group::export $N.onnx (T=$T, opset 17)"
python -I "$HERE/export_vae_moss.py" "$V" "$N.onnx" "$T"
ls -l "$N.onnx"
echo "::endgroup::"

echo "::group::qairt-converter (SOC=$SOC QUANT=$QUANT)"
if [ -z "$QUANT" ]; then
  qairt-converter --onnx_no_simplification --input_network "$N.onnx" --output_path "$N.dlc" --float_bitwidth 16
else
  # W8A16: fp32 DLC with fp32 I/O preserved, then quantise internal layers only.
  qairt-converter --onnx_no_simplification --input_network "$N.onnx" --output_path "$N.dlc" --preserve_io_datatype z img
fi
ls -l "$N.dlc"
echo "::endgroup::"

if [ -n "$QUANT" ]; then
  echo "::group::qairt-quantizer ($QUANT)"
  echo "$PWD/$N.onnx.z.bin" > calib.txt
  if [ "$QUANT" = "w8a16" ]; then
    qairt-quantizer --input_dlc "$N.dlc" --output_dlc "${N}_int.dlc" --input_list calib.txt \
      --act_bitwidth 16 --weights_bitwidth 8 --bias_bitwidth 32 --preserve_io_datatype
  elif [ "$QUANT" = "w8a8" ]; then
    qairt-quantizer --input_dlc "$N.dlc" --output_dlc "${N}_int.dlc" --input_list calib.txt \
      --act_bitwidth 8 --weights_bitwidth 8 --bias_bitwidth 32 --preserve_io_datatype
  else
    echo "unknown QUANT=$QUANT" >&2; exit 1
  fi
  ls -l "${N}_int.dlc"
  cp "${N}_int.dlc" "$N.dlc"
  echo "::endgroup::"
fi

echo "::group::htp config + qnn-context-binary-generator"
if [ -z "$QUANT" ]; then
  cat > "htp_config_$N.json" <<EOF
{"graphs":[{"vtcm_mb":$VTCM,"graph_names":["$N"],"O":3.0,"fp16_relaxed_precision":1}],"devices":[{"dsp_arch":"v69","soc_model":$SOC,"cores":[{"perf_profile":"burst","rpc_control_latency":100}]}]}
EOF
else
  cat > "htp_config_$N.json" <<EOF
{"graphs":[{"vtcm_mb":$VTCM,"graph_names":["$N"],"O":3.0}],"devices":[{"dsp_arch":"v69","soc_model":$SOC,"cores":[{"perf_profile":"burst","rpc_control_latency":100}]}]}
EOF
fi
cat > "htp_backend_$N.json" <<EOF
{"backend_extensions":{"shared_library_path":"libQnnHtpNetRunExtensions.so","config_file_path":"$PWD/htp_config_$N.json"}}
EOF
mkdir -p out; rm -f "out/$N.bin"
qnn-context-binary-generator --dlc_path "$N.dlc" --model "$LIB/libQnnModelDlc.so" --backend "$LIB/libQnnHtp.so" \
  --output_dir out --binary_file "$N" --config_file "htp_backend_$N.json" --log_level warn
ls -l "out/$N.bin"
cp "out/$N.bin" "$N.bin"
echo "::endgroup::"

echo "::group::what the context holds (qnn-context-binary-utility)"
qnn-context-binary-utility --context_binary "$N.bin" --json_file "$N.info.json" >/dev/null
python - "$N.info.json" <<'EOF'
import json, sys
j = json.load(open(sys.argv[1]))
def walk(o, path=""):
    if isinstance(o, dict):
        if "dimensions" in o and "name" in o:
            print("tensor", o.get("name"), "dims", o.get("dimensions"), "type", o.get("dataType"), "layout", o.get("dataFormat", o.get("layout")))
        for k, v in o.items():
            walk(v, path + "/" + k)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            walk(v, path)
walk(j)
print("graph names:", [g.get("info", {}).get("graphName") for g in j.get("info", {}).get("graphs", [])] or "see json")
EOF
echo "::endgroup::"
ls -l "$N.bin"; sha256sum "$N.bin"
