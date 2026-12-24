"""Headless local UI checks; never press pipeline controls or send a POST."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'.runtime/webqa-deps'))
from playwright.sync_api import sync_playwright


def main():
    output=ROOT/'runs/policy-diagnostics-dashboard-20261024';output.mkdir(exist_ok=True)
    errors=[];posts=[];result={}
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='msedge',headless=True,args=['--disable-gpu'])
        page=browser.new_page(viewport=dict(width=1512,height=1050),device_scale_factor=1)
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
        page.on('request',lambda r:posts.append(r.url) if r.method=='POST' else None)
        response=page.goto('http://127.0.0.1:18888/',wait_until='networkidle');assert response.status==200
        page.wait_for_function("() => document.querySelectorAll('#diagnostic-hero option').length>1")
        page.wait_for_function("() => document.querySelector('#request-diagnostic-heroes').children.length>1")
        assert '2,904' in page.locator('#request-diagnostic-summary').inner_text()
        assert '2,821' in page.locator('#request-diagnostic-summary').inner_text()
        assert '历史验证集' in page.locator('#motion-diagnostic-caption').inner_text()
        assert '训练未启用' in page.locator('#request-diagnostic-heroes').locator('xpath=ancestor::section[1]').inner_text()
        summary=page.locator('#motion-diagnostic-summary').inner_text();assert '47,278' in summary
        assert '钟馗 / 游走' in page.locator('#motion-diagnostic-note').inner_text()
        rows=page.locator('#motion-diagnostic-scenes tr').count();assert rows>=6
        page.wait_for_function("() => document.querySelectorAll('#fresh-evaluation-models tr').length===2")
        fresh=page.locator('#fresh-evaluation-summary').inner_text()
        assert '10,975' in fresh and '57.55%' in fresh and '61.97%' in fresh
        assert page.locator('#fresh-evaluation-heroes tr').count()==10
        assert '中途接入' in page.locator('#fresh-evaluation-note').inner_text()
        page.locator('#fresh-evaluation-panel').screenshot(path=str(output/'fresh-evaluation-desktop.png'))
        assert page.locator('#corrector-summary article').count()==4
        assert '主网络冻结' in page.locator('#corrector-panel').inner_text()
        assert page.locator('#corrector-comparison tr').count()>=1
        if page.locator('#corrector-comparison tr').count()>1:
            assert '59.75%' in page.locator('#corrector-comparison').inner_text()
            assert '62.11%' in page.locator('#corrector-comparison').inner_text()
            assert '暂不晋升' in page.locator('#corrector-note').inner_text()
            assert page.locator('#corrector-heroes tr').count()>1
        page.locator('#corrector-panel').screenshot(path=str(output/'corrector-desktop.png'))
        page.wait_for_function("() => document.querySelectorAll('#motion-objective-model option').length===2")
        assert page.locator('#motion-objective-scenes tr').count()==6
        all_scenes=page.locator('#motion-objective-scenes').inner_text()
        all_caption=page.locator('#motion-objective-caption').inner_text()
        choices=page.locator('#motion-objective-hero option').evaluate_all('(rows)=>rows.map(r=>r.value)')
        page.select_option('#motion-objective-hero','107' if '107' in choices else choices[1])
        assert page.locator('#motion-objective-scenes').inner_text()!=all_scenes
        assert page.locator('#motion-objective-caption').inner_text()!=all_caption
        page.select_option('#motion-objective-hero','all')
        page.select_option('#motion-objective-model','event-circular-residual')
        assert page.locator('#motion-objective-scenes tr').count()==6
        page.select_option('#motion-objective-model','circular-residual')
        page.locator('#motion-objectives-panel').screenshot(path=str(output/'objectives-desktop.png'))
        options=page.locator('#diagnostic-hero option').evaluate_all('(rows)=>rows.map(r=>r.value)')
        key='166:0' if '166:0' in options else options[1]
        page.select_option('#diagnostic-hero',key)
        assert page.locator('#motion-diagnostic-summary').inner_text()!=summary
        result['hero_role_filter']=key
        page.select_option('#diagnostic-hero','all')
        page.locator('#motion-diagnostic-panel').screenshot(path=str(output/'motion-desktop.png'))
        page.locator('#request-diagnostic-summary').locator('xpath=ancestor::section[1]').screenshot(path=str(output/'requests-desktop.png'))
        for width in (1512,1024,390):
            page.set_viewport_size(dict(width=width,height=1050 if width>500 else 844))
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),f'overflow at {width}'
        page.locator('#motion-diagnostic-panel').screenshot(path=str(output/'motion-mobile.png'))
        page.locator('#fresh-evaluation-panel').screenshot(path=str(output/'fresh-evaluation-mobile.png'))
        page.locator('#corrector-panel').screenshot(path=str(output/'corrector-mobile.png'))
        page.locator('#motion-objectives-panel').screenshot(path=str(output/'objectives-mobile.png'))
        stamp=page.locator('#research-time').inner_text();page.wait_for_timeout(5500)
        assert page.locator('#research-time').inner_text()!=stamp
        assert not errors,errors;assert not posts,posts
        result.update(scene_rows=rows,hero_options=len(options),javascript_errors=errors,
            post_requests=posts,responsive_widths=[1512,1024,390],auto_refresh=True)
        browser.close()
    (output/'checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
