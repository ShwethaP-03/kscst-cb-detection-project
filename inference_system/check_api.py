import json
import os
import urllib.request

def get(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = resp.read().decode('utf-8')
            return 200, data
    except Exception as e:
        return 0, f"ERROR: {e}"

if __name__ == '__main__':
    host = os.environ.get("API_BASE_URL", "http://127.0.0.1:8001")
    for path in ['/', '/health', '/alerts']:
        url = host + path
        status, data = get(url)
        print(f"=== {url} ===")
        if status == 200:
            # try to pretty-print JSON when possible
            try:
                parsed = json.loads(data)
                print(json.dumps(parsed, indent=2))
            except Exception:
                print(data[:1000])
        else:
            print(data)
        print()
