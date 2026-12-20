#!/bin/bash
# Anima's tiny decoder (TAEHV taew2_1, one 64x96 latent = 512x768 px) as fp16 QNN context binaries, one per Hexagon arch.
#   build_anima_vae.sh QAIRT_ROOT HEXANIMA_DIR TAEW_DIR WORKDIR "v69:36 v79:69" [VTCM_MB] [FP16] [QUANT]
# FP16=1 (default) is HexAnima's setting: fp16 DLC + fp16_relaxed_precision. SM7475 (7+ Gen 2) is v69 but its
# DSP rejects "Request feature fp16 enable with value 1 unsupported" (0x138d) -- even for an fp32 context,
# because the request comes from the QNN HTP runtime, not the context. So an fp32 context does NOT help.
# QUANT=w8a16: quantise the fp32 DLC to INT8 weights / INT16 activations with qairt-quantizer (calibration
# data = the exported latent anima_vae.onnx.z.bin). An integer graph does not request the fp16 feature at
# all -- this is the path for fp16-less SoCs. W8A16 is the working mode on v69 (see PITFALLS.md).
# QAIRT_ROOT = an unpacked SDK; HEXANIMA_DIR = the pinned HexAnima checkout (export/export_vae.py, taehv_torch.py);
# TAEW_DIR holds taew2_1.safetensors; each ARCH:SOC pair is a dsp_arch and its soc_model (v69:36 = SM8450, the
# 8 Gen 1 the route is for; v79:69 = SM8750, the S25 Ultra, for plumbing and timing tests only).
# VTCM_MB defaults to 8 (HexAnima's export/build_vae.sh). SM7475 / 7+ Gen 2 is v69 but has only 4 MB VTCM:
# pass VTCM_MB=4 to build a context whose activation scratch fits (the 8 MB one fails contextCreateFromBinary 0x138d).
# Output: WORKDIR/anima_vae_<arch>.bin (+ the ONNX, the fp32 DLC input, reference tensors, info json).
# Converter and generator settings are HexAnima's (export/build_vae.sh): fp16 DLC, O 3, fp16_relaxed_precision, burst.
# Called by .github/workflows/hexanima-vae.yml, job anima.
set -euo pipefail
Q=$1; HX=$2; T=$3; W=$4; ARCHES=${5:-"v69:36"}; VTCM=${6:-8}; FP16=${7:-1}; QUANT=${8:-}
HERE=$(cd "$(dirname "$0")" && pwd)
N=anima_vae
mkdir -p "$W"; cd "$W"
set +u; source "$Q/bin/envsetup.sh" >/dev/null; set -u
export QNN_SDK_ROOT=$Q
LIB=$Q/lib/x86_64-linux-clang

echo "::group::export $N.onnx (HexAnima's static TAEHV decoder, opset 13)"
python -I "$HERE/export_vae_anima.py" "$HX/export" "$T" "$N.onnx"
ls -l "$N.onnx"
echo "::endgroup::"

echo "::group::qairt-converter (FP16=$FP16 QUANT=$QUANT)"
if [ "$FP16" = "1" ] && [ -z "$QUANT" ]; then
  qairt-converter --onnx_no_simplification --input_network "$N.onnx" --output_path "$N.dlc" --float_bitwidth 16
elif [ -n "$QUANT" ]; then
  # Quantisation starts from an fp32 DLC. preserve_io_datatype keeps the graph's z/img tensors fp32 so
  # vaerun's host-side fp32 memcpy still works (only the internal layers are int8/int16).
  qairt-converter --onnx_no_simplification --input_network "$N.onnx" --output_path "$N.dlc" --preserve_io_datatype z img
else
  # Quantisation starts from an fp32 DLC; an fp32 context alone still triggers the fp16 feature request.
  qairt-converter --onnx_no_simplification --input_network "$N.onnx" --output_path "$N.dlc"
fi
ls -l "$N.dlc"
echo "::endgroup::"

if [ -n "$QUANT" ]; then
  echo "::group::qairt-quantizer ($QUANT)"
  # qairt-quantizer takes a plain-path calibration list (one sample per line, single input).
  # The exported latent is a representative TAEHV input; more samples can be added later if quality suffers.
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
  cp "${N}_int.dlc" "$N.dlc"   # generator below uses $N.dlc
  echo "::endgroup::"
fi

for pair in $ARCHES; do
  A=${pair%%:*}; SOC=${pair##*:}; B=${N}_$A
  echo "::group::context $B (dsp_arch $A, soc_model $SOC)"
  if [ "$FP16" = "1" ]; then
    cat > "htp_config_$B.json" <<EOF
{"graphs":[{"vtcm_mb":$VTCM,"graph_names":["$N"],"O":3.0,"fp16_relaxed_precision":1}],"devices":[{"dsp_arch":"$A","soc_model":$SOC,"cores":[{"perf_profile":"burst","rpc_control_latency":100}]}]}
EOF
  else
    cat > "htp_config_$B.json" <<EOF
{"graphs":[{"vtcm_mb":$VTCM,"graph_names":["$N"],"O":3.0}],"devices":[{"dsp_arch":"$A","soc_model":$SOC,"cores":[{"perf_profile":"burst","rpc_control_latency":100}]}]}
EOF
  fi
  cat > "htp_backend_$B.json" <<EOF
{"backend_extensions":{"shared_library_path":"libQnnHtpNetRunExtensions.so","config_file_path":"$PWD/htp_config_$B.json"}}
EOF
  mkdir -p out; rm -f "out/$B.bin"
  qnn-context-binary-generator --dlc_path "$N.dlc" --model "$LIB/libQnnModelDlc.so" --backend "$LIB/libQnnHtp.so" \
    --output_dir out --binary_file "$B" --config_file "htp_backend_$B.json" --log_level warn
  cp "out/$B.bin" "$B.bin"
  qnn-context-binary-utility --context_binary "$B.bin" --json_file "$B.info.json" >/dev/null
  python -I - "$B.info.json" <<'EOF'
import json, sys
j = json.load(open(sys.argv[1]))
def walk(o):
    if isinstance(o, dict):
        if "dimensions" in o and "name" in o:
            print("tensor", o.get("name"), "dims", o.get("dimensions"), "type", o.get("dataType"))
        for v in o.values():
            walk(v)
    elif isinstance(o, list):
        for v in o:
            walk(v)
walk(j)
EOF
  ls -l "$B.bin"; sha256sum "$B.bin"
  echo "::endgroup::"
done
