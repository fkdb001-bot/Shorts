# 남자 3번 목소리(Qwen3-TTS 1.7B Base, Apache-2.0) 준비. 쓰는 법: bash tools/setup_voice.sh 작업폴더
set -e
T=$(cd "$(dirname "$0")" && pwd); W=$1
cp $T/voice3.py $T/voice3_ref.wav $T/voice3_ref.txt $T/check_whisper.py $W/
[ -x /tmp/qv/bin/python ] || python3 -m venv /tmp/qv
/tmp/qv/bin/pip install -q torch torchaudio qwen-tts soundfile scipy
mkdir -p /tmp/tts/wh; cd /tmp/tts/wh
[ -d sherpa-onnx-whisper-small ] || curl -sSfL https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-small.tar.bz2 | tar xj
cat > /tmp/l.json <<'J'
[{"id":"test","v":"목소리 준비가 끝났어요.","s":1.0}]
J
cd $W && /tmp/qv/bin/python voice3.py /tmp/l.json /tmp/v3c
