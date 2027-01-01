import sys,glob,soundfile as sf,sherpa_onnx as so,numpy as np
D=glob.glob('/tmp/tts/wh/*')[0]; r=so.OfflineRecognizer.from_whisper(encoder=D+'/small-encoder.int8.onnx',decoder=D+'/small-decoder.int8.onnx',tokens=D+'/small-tokens.txt',language='ko',num_threads=4)
for f in sys.argv[1:]:
    x,sr=sf.read(f,dtype='float32'); w=r.create_stream(); w.accept_waveform(sr,np.r_[x,np.zeros(sr,np.float32)]); r.decode_stream(w); print(f,w.result.text)
