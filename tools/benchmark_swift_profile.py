import json, sys, time, urllib.request
label, out = sys.argv[1:]
url='http://127.0.0.1:8080/v1/chat/completions'
def sample(i, limit):
    code='\n'.join(f'def item_{j}(rows):\n    result = {{}}\n    for row in rows:\n        key = row.get("field_{j}")\n        result[key] = result.get(key, 0) + 1\n    return result\n' for j in range(12))
    prompt=f'Caso {i}. Revise o código Python abaixo e implemente uma versão robusta com testes e tratamento de entradas inválidas.\n{code}\nEntregue código completo e testes.'
    body={'model':'qwen4-swift-35b-a3b','messages':[{'role':'user','content':prompt}], 'temperature':0,'reasoning_effort':'off','max_tokens':limit,'seed':42,'stream':False}
    req=urllib.request.Request(url,json.dumps(body).encode(),{'Content-Type':'application/json'})
    t=time.monotonic()
    with urllib.request.urlopen(req,timeout=180) as f: r=json.load(f)
    tms=r['timings']; u=r['usage']; c=u.get('prompt_tokens_details',{}).get('cached_tokens',0)
    row={'profile':label,'sample':i,'prompt':u['prompt_tokens'],'cached':c,'tokens':u['completion_tokens'],'decode':tms['predicted_per_second'],'prefill':tms['prompt_per_second'],'elapsed':round(time.monotonic()-t,2),'valid':bool((r['choices'][0]['message'].get('content') or '').strip())}
    return row
sample(0,32)
for i in range(1,7):
    row=sample(i,96)
    with open(out,'a') as f: f.write(json.dumps(row)+'\n')
    print(label,i,round(row['decode'],1),round(row['prefill'],1),row['tokens'],flush=True)
