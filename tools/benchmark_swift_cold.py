import json, sys, time, urllib.request, uuid
from pathlib import Path
label, out=sys.argv[1:]
url='http://127.0.0.1:8080/v1/chat/completions'
code='\n'.join(f'def item_{j}(rows):\n    result = {{}}\n    for row in rows:\n        key = row.get("field_{j}")\n        result[key] = result.get(key, 0) + 1\n    return result\n' for j in range(24))
for i in range(7):
 prompt=f'# Referência {uuid.uuid4().hex}\nRevise o código Python e implemente uma versão robusta com testes e tratamento de entradas inválidas.\n{code}\nEntregue código completo e testes.'
 body={'model':'qwen4-swift-35b-a3b','messages':[{'role':'user','content':prompt}], 'temperature':0,'reasoning_effort':'off','max_tokens':32 if i==0 else 96,'seed':42,'stream':False}
 req=urllib.request.Request(url,json.dumps(body).encode(),{'Content-Type':'application/json'})
 t=time.monotonic()
 with urllib.request.urlopen(req,timeout=240) as f:r=json.load(f)
 tm=r['timings'];u=r['usage'];cached=u.get('prompt_tokens_details',{}).get('cached_tokens',0)
 row={'profile':label,'sample':i,'prompt':u['prompt_tokens'],'cached':cached,'tokens':u['completion_tokens'],'decode':tm['predicted_per_second'],'prefill':tm['prompt_per_second'],'elapsed':round(time.monotonic()-t,2),'valid':bool((r['choices'][0]['message'].get('content') or '').strip())}
 if i:
  with open(out,'a') as f:f.write(json.dumps(row)+'\n')
  print(label,i,'cached',cached,'prefill',round(row['prefill'],1),'decode',round(row['decode'],1),flush=True)
