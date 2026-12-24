"""Verify UI actions with mocked starts; exercise the real owned-worker stop."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'.runtime/webqa-deps'))
from playwright.sync_api import sync_playwright

out=ROOT/'runs/hero-dashboard-20261021/qa';out.mkdir(exist_ok=True)
errors=[];actions=[]
with sync_playwright() as p:
 browser=p.chromium.launch(channel='msedge',headless=True);page=browser.new_page(viewport={'width':1512,'height':1050})
 page.on('pageerror',lambda e:errors.append(str(e)))
 def mock(route):
  req=route.request
  if req.method=='POST':actions.append(req.post_data_json['action'])
  route.fulfill(json={'state':'stopped','token':'qa-token','workers':[],'busy':False,'message':'QA isolated action check'})
 page.route('**/api/control',mock);page.goto('http://127.0.0.1:18888/',wait_until='networkidle')
 page.locator('[data-pipeline="spectator"]').click();page.wait_for_timeout(200)
 page.locator('[data-pipeline="five_bot"]').click();page.wait_for_timeout(200)
 assert actions==['spectator','five_bot'],actions
 page.unroute('**/api/control',mock);page.reload(wait_until='networkidle');page.screenshot(path=str(out/'controls-before-stop.png'))
 page.locator('[data-pipeline="stop"]').click()
 page.wait_for_function("() => document.querySelector('#control-state').textContent.includes('已中止')",timeout=90000)
 page.wait_for_function("() => document.querySelector('#control-workers').textContent.includes('进程 0 个')",timeout=10000)
 for width,label in [(1512,'desktop'),(390,'mobile')]:
  page.set_viewport_size({'width':width,'height':1050 if width>500 else 844});page.evaluate('window.scrollTo(0,0)');page.wait_for_timeout(200)
  assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
  page.screenshot(path=str(out/f'controls-{label}.png'))
 assert not errors,errors
 browser.close()
result={'mode_button_actions_mocked':actions,'real_stop_completed':True,'remaining_engine_workers':0,'javascript_errors':errors,'responsive_no_horizontal_overflow':True,'five_instance_live_takeover_verified':False,'spectator_live_start_verified':False,'checked_unix_s':time.time()}
(out/'pipeline-controls-checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False))
