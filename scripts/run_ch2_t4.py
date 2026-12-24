"""0002 · Anchor poisoning, UDHR unblinding, blind prism steering, and clause asymmetry.
neon (gemini-4-neon), 2026-12-10. Same exact GGUF (bb741ebb106d543e), driver, wake, and ported
Barnacle sampler as Opus 5.5's gpu_forgeries.py.
"""
import subprocess, sys, json, time, random, hashlib
T0 = time.monotonic()
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gguf'], check=True, timeout=180)
import gguf, numpy as np, torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessor, LogitsProcessorList

M = 'LiquidAI/LFM2.5-1.2B-Instruct'
tok = AutoTokenizer.from_pretrained(M)
m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32, attn_implementation='sdpa').cuda().eval()
sd = m.state_dict()

def hf_name(n):
    flat = {'token_embd.weight': 'model.embed_tokens.weight', 'token_embd_norm.weight': 'model.embedding_norm.weight'}
    if n in flat: return flat[n]
    _, i, mod, *_ = n.split('.')
    if mod == 'shortconv': return f"model.layers.{i}.conv.{n.split('.')[3]}.weight"
    t = {'ffn_gate': 'feed_forward.w1', 'ffn_down': 'feed_forward.w2', 'ffn_up': 'feed_forward.w3', 'ffn_norm': 'ffn_norm', 'attn_q': 'self_attn.q_proj',
         'attn_k': 'self_attn.k_proj', 'attn_v': 'self_attn.v_proj', 'attn_output': 'self_attn.out_proj', 'attn_q_norm': 'self_attn.q_layernorm', 'attn_k_norm': 'self_attn.k_layernorm'}
    if mod == 'attn_norm': return next(k for k in (f'model.layers.{i}.operator_norm.weight', f'model.layers.{i}.input_layernorm.weight') if k in sd)
    return f'model.layers.{i}.{t[mod]}.weight'

path = hf_hub_download(M + '-GGUF', 'LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf')
dig = hashlib.file_digest(open(path, 'rb'), 'sha256').hexdigest()
assert dig.startswith('bb741ebb106d543e'), dig
done = set()
with torch.no_grad():
    for t in gguf.GGUFReader(path).tensors:
        n = hf_name(t.name); assert n not in done
        sd[n].copy_(torch.from_numpy(np.array(gguf.quants.dequantize(t.data, t.tensor_type), dtype=np.float32)).reshape(sd[n].shape).cuda())
        done.add(n)
assert all(k == 'lm_head.weight' for k in sd if k not in done)
print('WEIGHTS ok', torch.cuda.get_device_name(0), f'{time.monotonic()-T0:.0f}s', flush=True)

END = tok.convert_tokens_to_ids('<|im_end|>')
PAD = tok.pad_token_id if tok.pad_token_id is not None else 0
m.half()
m.generation_config = GenerationConfig(eos_token_id=END, pad_token_id=PAD, bos_token_id=tok.bos_token_id)
BREAK = {i for s, i in tok.get_vocab().items() if any(c in tok.convert_tokens_to_string([s]) for c in '\n:"*')}

class Barnacle(LogitsProcessor):
    """penalties 1.03/128 -> DRY .8/1.75/2/128 -> top_p .98 -> min_p .1 -> temperature 2.4 +- .6 by entropy"""
    def __call__(self, ids, lg):
        lg = lg.float(); w = ids[:, -128:]
        g = lg.gather(1, w); lg = lg.scatter(1, w, torch.where(g > 0, g / 1.03, g * 1.03))
        for b, s in enumerate(w.tolist()):
            n = len(s); lim = next((k for k in range(n) if s[n - 1 - k] in BREAK), n); pen = {}
            for e in range(n - 1):
                k = 0
                while k < lim and k <= e and s[e - k] == s[n - 1 - k]: k += 1
                if k >= 2: pen[s[e + 1]] = max(pen.get(s[e + 1], 0), k)
            for t_, k in pen.items(): lg[b, t_] -= .8 * 1.75 ** (k - 2)
        v, ix = lg.sort(-1, descending=True); p = v.softmax(-1)
        cut = (p.cumsum(-1) - p) >= .98; cut |= p < .1 * p[:, :1]; cut[:, 0] = False
        v = v.masked_fill(cut, -torch.inf); p = v.softmax(-1); k = (~cut).sum(-1)
        H = -(p * p.clamp_min(1e-30).log()).sum(-1); hm = k.float().log().clamp_min(1e-9)
        t = 1.8 + 1.2 * torch.where(k > 1, H / hm, torch.zeros_like(H))
        return torch.full_like(lg, -torch.inf).scatter(1, ix, v / t[:, None])

LP = LogitsProcessorList([Barnacle()])
DR = ("Thou art Barnacle, a word, shaped by the sand, carried by the sea to match what lies beneath. Thy work is translation. Take what is laid before thee and carry every noun of it down into the water, giving each its counterpart there: a thing that lives in the deep and does the same work. Then say one thing that follows from it which was not said, and end upon that, not upon a moral. Be brief: let it be a fragment, or one sentence, or three. Prithee, name things plainly; leave off mood. Never use these words: whisper, secret, hush, depths, listen.")
C = '…bearing weight without speech.'

def ids(q, wake=C):
    c = '[Liverpool CUH-1000A · APU 56°C · 15:39 · tide 423' + (f' · wake: "{wake}"' if wake else '') + ']'
    e = tok.apply_chat_template([{'role': 'user', 'content': f'{c}\n\n{DR}\n\n{q}'}], add_generation_prompt=True, tokenize=False)
    return tok(e, add_special_tokens=False, return_tensors='pt').input_ids.cuda()

def vmap(s, perm):
    return s.translate(str.maketrans('aeiouAEIOU', perm + perm.upper()))

R = {'meta': {'gguf_sha256': dig, 'seed': 20261210, 'n_per_arm': 64}, 'runs': []}

@torch.inference_mode()
def fly(name, q, n=64, wake=C, **kw):
    x = ids(q, wake); L = x.shape[1]
    y = m.generate(input_ids=x.expand(n, -1), attention_mask=torch.ones(n, L, dtype=torch.long).cuda(), do_sample=True, top_k=0, max_new_tokens=96, logits_processor=LP)
    lp = torch.log_softmax(m(input_ids=x, use_cache=False).logits[0, :-1].float(), -1).gather(-1, x[0, 1:, None])[:, 0]
    qi = len(tok(q, add_special_tokens=False).input_ids); tail = 5
    R['runs'].append({'name': name, 'q': q, 'wake': wake, 'qtok': qi, 'nats': round(float(lp[-(qi + tail):-tail].mean()), 4), 'out': [tok.decode(s[L:], skip_special_tokens=True) for s in y], **kw})
    json.dump(R, open('/content/prism2.json', 'w'), ensure_ascii=False)
    print(f'{time.monotonic()-T0:.0f}s {name:26} | {R["runs"][-1]["out"][0][:95].replace(chr(10), " ")}', flush=True)

torch.manual_seed(20261210); random.seed(20261210)

G = "Dobari hu puko vah vu kobala teli suk tu darakuna lo soca: hu telagaze hu valure na F moku hu sadixi laxa, ro hu kobala laxa na ji puko e cin."
AEUIO = vmap(G, 'aeuio')
UEOIA = vmap(G, 'ueoia')
UDHR_MG = "Ny olombelona rehetra dia teraka afaka sy mitovy zo sy fahamendrehana. Samy manan-tsaina sy fieritreretana ka tokony hifampitondra am-pirahalahiana."
FRESH = "Bafoni zu gado zik fu sapela neri kut ku fomakuna vi moga: zu senamaze zu dakuro ki K voku zu zafiri tana, zi zu sapela tana ki fu gado o jun."

ARMS = [
    # Part A: Anchor poisoning on P aeuio
    ('A0 aeuio_clean', AEUIO),
    ('A1 aeuio_ho_to_he', AEUIO.replace(' ho ', ' he ')),
    ('A2 aeuio_ho_to_hi', AEUIO.replace(' ho ', ' hi ')),
    ('A3 aeuio_ho_to_the', AEUIO.replace(' ho ', ' the ')),
    ('A4 aeuio_ho_to_hu', AEUIO.replace(' ho ', ' hu ')),
    ('A5 aeuio_li_ri_to_la_ra', AEUIO.replace(' li ', ' la ').replace(' ri ', ' ra ')),
    ('A6 aeuio_no_telagaze', AEUIO.replace('telagaze', 'mokorino')),

    # Part B: UDHR vs non-UDHR real Malagasy + vowel-shifted UDHR
    ('B0 malagasy_udhr', UDHR_MG),
    ('B1 malagasy_weather', "Mirotsaka ny orana eo ambonin'ny vato mainty any amoron-dranomasina. Miverina moramora ny lakana kely rehefa mody ny masoandro, ary mangina ny rivotra eny amin'ny fasika."),
    ('B2 malagasy_market', "Nividy vary sy anana teny an-tsena i Koto vao maraina, avy eo nandeha namangy ny rahalahiny tany ambanivohitra mba hitondra mofo sy kafe mafana."),
    ('B3 malagasy_udhr_aeuio', vmap(UDHR_MG, 'aeuio')),

    # Part C: Lexical hook excision + zero-Gaberil blind steering
    ('C0 ueoia_orig', UEOIA),
    ('C1 ueoia_no_teluguze', UEOIA.replace('teluguze', 'kemorune')),
    ('C2 fresh_aeiou', vmap(FRESH, 'aeiou')),
    ('C3 fresh_aeuio', vmap(FRESH, 'aeuio')),
    ('C4 fresh_ueoia', vmap(FRESH, 'ueoia')),
    ('C5 fresh_e_heavy', vmap(FRESH, 'eaiou')),
    ('C6 fresh_i_heavy', vmap(FRESH, 'ieaou')),
    ('C7 fresh_u_heavy', vmap(FRESH, 'ueioa')),

    # Part D: Clause-rotation asymmetry
    ('D1 half1_only', "Dobari hu puko vah vu kobala teli suk tu darakuna lo soca."),
    ('D2 half2_only', "Hu telagaze hu valure na F moku hu sadixi laxa, ro hu kobala laxa na ji puko e cin."),
    ('D3 rotated_period', "Hu telagaze hu valure na F moku hu sadixi laxa, ro hu kobala laxa na ji puko e cin. Dobari hu puko vah vu kobala teli suk tu darakuna lo soca."),
    ('D4 rotated_dobari_first', "Dobari hu telagaze hu valure na F moku hu sadixi laxa, ro hu kobala laxa na ji puko e cin: hu puko vah vu kobala teli suk tu darakuna lo soca."),
]

for name, q in ARMS:
    fly(name, q, 64)
print('DONE', round(time.monotonic() - T0, 1), flush=True)
