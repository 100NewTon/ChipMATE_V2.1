"""A stand-in for both vLLM servers: answers the Verilog and Python prompts of VeriThoughts problems without a model.

A Verilog answer is the reference design with probability GOOD[(temperature, top_k)] (default 0.3), else a design with
every output inverted. Python answers are junk, so no pair ever agrees and every run takes its second round.
Used by test_calibrate.py. By hand: python3 tests/fake_vllm.py PORT [GOOD as JSON, e.g. '{"0.8,20": 0.9}']
"""
import json, os, random, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [ROOT, os.path.join(ROOT, 'paper_repro', 'memory_src')]
from build_verified_set import top_module  # noqa: E402
from chipmate.cross_verify import parse_ports  # noqa: E402


def inverted(code):
    """`code` wrapped so that every output is its complement: compiles, moves, and is always wrong."""
    top = top_module(code)
    seg = code[re.search(rf'\bmodule\s+{top}\b', code).start():]
    ins, outs = parse_ports(seg)
    decl = [f'input [{w - 1}:0] {n}' for n, w in ins] + [f'output [{w - 1}:0] {n}' for n, w in outs]
    return (re.sub(rf'\bmodule\s+{top}\b', 'module inner_dut', code) + f'\nmodule {top}({", ".join(decl)});\n'
            + ''.join(f'wire [{w - 1}:0] {n}_i;\nassign {n} = ~{n}_i;\n' for n, w in outs)
            + f'inner_dut u({", ".join([f".{n}({n})" for n, _ in ins] + [f".{n}({n}_i)" for n, _ in outs])});\nendmodule')


def serve(port, refs, good, delay=0.0):
    """Start the server in a thread. server.seen counts requests per (temperature, top_k, top_p, logprobs)."""
    rng, lock = random.Random(0), threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body, kind='application/json'):
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/metrics':
                return self.reply((f'vllm:num_requests_running{{engine="0"}} 3.0\nvllm:num_requests_waiting{{engine="0"}} 1.0\n'
                                   f'vllm:kv_cache_usage_perc{{engine="0"}} 0.42\n'
                                   f'vllm:generation_tokens_total{{engine="0"}} {srv.tokens}.0\n').encode(), 'text/plain')
            self.reply(b'{"object": "list", "data": []}')

        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            key = (q['temperature'], q.get('top_k'), q['top_p'], bool(q.get('logprobs')))
            prompt = q['messages'][0]['content']
            time.sleep(srv.delay)
            with lock:
                srv.seen[key] = srv.seen.get(key, 0) + 1
                srv.cards += 'Example from a DIFFERENT problem' in prompt
                ok = rng.random() < good.get(key[:2], 0.3)
            if 'Python' in prompt.split('Question')[0]:
                text = '<think>no idea</think><answer>\n```python\nclass TopModule:\n    pass\n```\n</answer>'
            else:
                asked = prompt.split('Question:\n', 1)[1]  # feedback or a memory card may follow the question
                ref = refs.get(asked.removesuffix('\n\nAnswer:\n')) or refs[max((s for s in refs if asked.startswith(s)), key=len)]
                text = f'<think>é</think><answer>\n```verilog\n{ref if ok else inverted(ref)}\n```\n</answer>'
            toks = re.findall(r'\w+|\W', text)
            with lock:
                srv.tokens += len(toks)
            lp = {'content': [{'token': t, 'bytes': list(t.encode()), 'logprob': -0.5, 'top_logprobs': []} for t in toks]}
            self.reply(json.dumps({
                'id': 'x', 'object': 'chat.completion', 'created': 0, 'model': q['model'],
                'usage': {'prompt_tokens': 1, 'completion_tokens': len(toks), 'total_tokens': len(toks) + 1},
                'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': text},
                             'logprobs': lp if q.get('logprobs') else None}]}).encode())

    class Server(ThreadingHTTPServer):
        request_queue_size = 1024  # the default 5 drops connections when a round starts, and those requests hang

    srv = Server(('127.0.0.1', port), H)
    srv.handle_error = lambda *a: None  # clients killed in the middle of a request
    srv.seen, srv.cards, srv.tokens, srv.delay = {}, 0, 0, delay
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def verithoughts():
    """Spec -> reference design."""
    path = os.path.join(ROOT, '..', 'data', 'memory_src', 'verified_dataset.jsonl')
    return {r['spec']: r['verilog'] for r in map(json.loads, open(path)) if r['source'] == 'verithoughts'}


if __name__ == '__main__':
    good = {(float(k.split(',')[0]), int(k.split(',')[1])): v for k, v in json.loads(sys.argv[2] if len(sys.argv) > 2 else '{}').items()}
    serve(int(sys.argv[1]), verithoughts(), good, delay=float(os.environ.get('DELAY', 0.5)))
    print('fake server up', flush=True)
    threading.Event().wait()
