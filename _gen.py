from pathlib import Path
Path('app.py').write_text('\n'.join(b) + '\n', encoding='utf-8'); print('OK app.py')
