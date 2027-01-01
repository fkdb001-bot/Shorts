"""쇼츠 내레이션 목소리 3번 (30대 남자, 허스키). Qwen3-TTS 1.7B Base, Apache-2.0.
준비: python3 -m venv /tmp/qv && /tmp/qv/bin/pip install torch torchaudio qwen-tts soundfile scipy   (PyPI, 약 수 GB)
      모델은 첫 실행 때 huggingface.co 에서 /tmp/m/base 로 받는다(약 4.3GB, 파일 호스트 us.aws.cdn.hf.co).
사용: /tmp/qv/bin/python voice3.py lines.json out_dir [id ...]
      lines.json = [{"id":"l1","v":"읽을 말","s":1.12}, ...]  s 는 빠르기(없으면 1.0. 이 목소리는 원래 빨라서 0.95~1.05 권장). 숫자는 한글로 풀어 쓴다.
출력: out_dir/<id>.wav (44.1kHz mono, rms .12, 앞뒤 무음 정리). 같은 폴더에 voice3_ref.wav 가 있어야 한다."""
import sys,json,os,subprocess as sp,time,hashlib,numpy as np,soundfile as sf
from scipy.signal import resample_poly
H=os.path.dirname(os.path.abspath(__file__)); M='/tmp/m/base'; SR=44100
REF=open(H+'/voice3_ref.txt',encoding='utf8').read().strip()
F='config.json generation_config.json merges.txt model.safetensors preprocessor_config.json speech_tokenizer/config.json speech_tokenizer/configuration.json speech_tokenizer/model.safetensors speech_tokenizer/preprocessor_config.json tokenizer_config.json vocab.json'.split()
def fetch():
    if os.path.exists(M+'/.ok'): return
    P=[sp.Popen(['curl','-sSfL','--retry','3','--create-dirs','-o',f'{M}/{f}',f'https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/resolve/main/{f}']) for f in F]
    assert all(p.wait()==0 for p in P),'모델 받기 실패'; open(M+'/.ok','w').close()
def tidy(x,s):
    x=resample_poly(x,147,80); h=441; k=len(x)//h; en=np.sqrt((x[:k*h].reshape(k,h)**2).mean(1)); q=en<.03*np.percentile(en,95)
    I=np.where(en>.012*np.percentile(en,95))[0]; i=max(0,I[0]-2); end=min(k,I[-1]+9); out=[]
    while i<end:
        j=i
        while j<end and q[j]==q[i]: j+=1
        z=x[i*h:j*h]
        if q[i] and j-i>26:
            a=z[:13*h].copy(); c=z[-13*h:].copy(); r=np.linspace(0,1,2*h); a[-2*h:]*=r[::-1]; c[:2*h]*=r; z=np.r_[a,c]
        out.append(z); i=j
    x=np.concatenate(out); p=sp.run(['ffmpeg','-v','error','-f','f32le','-ar',str(SR),'-ac','1','-i','-','-af',f'atempo={s}','-f','f32le','-'],input=x.astype(np.float32).tobytes(),capture_output=True,check=True)
    x=np.frombuffer(p.stdout,np.float32); return np.clip(x/np.sqrt((x**2).mean())*.12,-.98,.98)
if __name__=='__main__':
    L=json.load(open(sys.argv[1],encoding='utf8')); O=sys.argv[2]; ids=sys.argv[3:]; os.makedirs(O,exist_ok=True)
    L=[l for l in L if not ids or l['id'] in ids]; fetch(); t=time.time()
    import torch; from qwen_tts import Qwen3TTSModel
    torch.set_num_threads(os.cpu_count()); m=Qwen3TTSModel.from_pretrained(M,device_map='cpu',dtype=torch.bfloat16); P=m.create_voice_clone_prompt(ref_audio=H+'/voice3_ref.wav',ref_text=REF)
    torch.manual_seed(int(os.environ.get('SEED','5')))
    for i in range(0,len(L),5):
        B=L[i:i+5]; w,sr=m.generate_voice_clone(text=[l['v'] for l in B],language=['Korean']*len(B),voice_clone_prompt=P*len(B),max_new_tokens=int(max(len(l['v']) for l in B)*4+40)); assert sr==24000
        for l,x in zip(B,w): y=tidy(x,l.get('s',1.0)); sf.write(f"{O}/{l['id']}.wav",y,SR); print(l['id'],round(len(y)/SR,2),flush=True)
    print('걸린 시간',round(time.time()-t),'초')
