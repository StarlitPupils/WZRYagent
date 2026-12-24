"""Read-only browser checks of active, stale and completed training projection."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'.runtime/webqa-deps'))
from playwright.sync_api import sync_playwright

def main():
    output=ROOT/'runs/training-continuation-20261024/live-dashboard';output.mkdir(parents=True,exist_ok=True)
    errors=[];posts=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='msedge',headless=True,args=['--disable-gpu'])
        page=browser.new_page(viewport=dict(width=1512,height=1050))
        page.on('pageerror',lambda e:errors.append(str(e)));page.on('request',lambda r:posts.append(r.url) if r.method=='POST' else None)
        page.goto('http://127.0.0.1:18888/',wait_until='networkidle')
        page.wait_for_function("()=>document.querySelector('#training-run-metrics').children.length===4")
        actual=page.request.get('http://127.0.0.1:18888/api/research').json()
        assert actual['training_live'].get('output_name')
        if actual['training_live']['progress'].get('stage')=='training':assert actual['training_live']['progress'].get('train_windows')
        for width in (1512,1024,390):
            page.set_viewport_size(dict(width=width,height=1050 if width>500 else 844))
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),f'overflow at {width}'
            page.locator('#training-run-panel').screenshot(path=str(output/f'live-{width}.png'))
        live_text=page.locator('#training-run-panel').inner_text()
        if actual['training_live'].get('mixture'):assert '80%' in live_text and '20%' in live_text
        stamp=page.locator('#research-time').inner_text();page.wait_for_timeout(5500)
        assert page.locator('#research-time').inner_text()!=stamp
        fixture=json.loads(json.dumps(actual));fixture['training_live'].update(owner_running=True,completion_verified=False,stale=True,age_s=90)
        page.route('**/api/research',lambda route:route.fulfill(json=fixture));page.reload(wait_until='networkidle')
        page.wait_for_function("()=>document.querySelector('#training-run-state').textContent.includes('更新较慢')")
        assert '90 秒前' in page.locator('#training-run-note').inner_text()
        fixture['training_live'].update(owner_running=False,stale=False,completion_verified=True,completed_epochs=4,selected_epoch=2)
        page.reload(wait_until='networkidle');page.wait_for_function("()=>document.querySelector('#training-run-state').textContent==='本轮已完成'")
        assert '4 轮完成' in page.locator('#training-run-metrics').inner_text()
        assert '选用第 2 轮' in page.locator('#training-run-metrics').inner_text()
        assert page.locator('#training-run-progress').get_attribute('aria-valuenow')=='100'
        assert not errors,errors;assert not posts,posts
        result=dict(responsive_widths=[1512,1024,390],active_snapshot=actual['training_live'],stale_and_completed_views=True,
            javascript_errors=errors,post_requests=posts,auto_refresh=True,game_input_dispatches=0)
        (output/'qa.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');browser.close()
    print(json.dumps(dict(responsive=True,lifecycle_states=True,errors=0,post_requests=0)))

if __name__=='__main__':main()
