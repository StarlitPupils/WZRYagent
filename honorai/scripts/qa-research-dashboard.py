"""Browser checks for the single local dashboard, using installed Edge headless."""
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.runtime/webqa-deps'))
from playwright.sync_api import sync_playwright


def main():
    output=ROOT/'runs/hero-dashboard-20261021/qa';output.mkdir(exist_ok=True)
    results={};errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport={'width':1512,'height':1050},device_scale_factor=1)
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
        response=page.goto('http://127.0.0.1:18888/',wait_until='networkidle')
        assert response.status==200
        page.wait_for_function("() => document.querySelectorAll('#model-select option').length > 2")
        page.screenshot(path=str(output/'research-desktop-first.png'))
        page.screenshot(path=str(output/'research-desktop-full.png'),full_page=True)
        results['model_options']=page.locator('#model-select option').count()
        assert results['model_options']>10
        assert '职业回放' in page.locator('#model-overview').inner_text()
        current_model=page.locator('#model-select').input_value()
        assert '没有独立样本' in page.locator('#evaluation-grid').inner_text()
        results['current_candidate_no_holdout_explicit']=True
        page.select_option('#model-select','nine-hero-latency-gpu-20261021-185354')
        assert '63.6%' in page.locator('#evaluation-grid').inner_text()
        assert page.locator('#role-comparison .role-row').count()==6
        page.locator('#models').screenshot(path=str(output/'research-model-evaluation.png'))
        page.select_option('#partition-select','validation')
        assert '63.8%' in page.locator('#evaluation-grid').inner_text()
        results['test_validation_switch']=True
        page.select_option('#model-select','cooperative-candidate')
        assert '团队时间行' in page.locator('#model-overview').inner_text()
        results['cooperative_model_present']=True
        page.select_option('#model-select','recurrent-candidate')
        assert '恢复召回' in page.locator('#role-comparison').inner_text()
        results['recurrent_per_action_metrics']=True
        page.fill('#model-search','professional')
        matched=page.locator('#model-registry tbody tr[data-model]')
        assert matched.count()>=1
        assert all('professional' in value for value in matched.evaluate_all('(rows) => rows.map(r => r.dataset.model)'))
        page.fill('#model-search','no-matching-model-xyz')
        assert '没有匹配模型' in page.locator('#model-registry tbody').inner_text()
        page.fill('#model-search','')
        results['model_search']=True
        page.select_option('#volume-kind','分析观测')
        assert page.locator('#volume-bars .volume-row').count()>0
        results['archive_type_comparison']=True
        with page.expect_download() as dl:
            page.click('#research-export')
        dl.value.save_as(str(output/'exported-research.json'))
        exported=json.loads((output/'exported-research.json').read_text('utf-8'))
        assert exported['schema']=='honor-research-dashboard-v1'
        results['export_snapshot']=True
        page.wait_for_function("() => document.querySelectorAll('#hero-table tbody tr[data-actor]').length > 0")
        before=page.locator('#hero-table tbody tr[data-actor]').count()
        page.locator('[data-camp="enemy"]').click()
        after=page.locator('#hero-table tbody tr[data-actor]').count()
        assert 0<after<before
        assert page.locator('[data-camp="friendly"]').inner_text()=='蓝方'
        assert page.locator('[data-camp="enemy"]').inner_text()=='红方'
        page.locator('[data-view="skill"]').click()
        assert '真实命中率' in page.locator('#hero-table thead').inner_text()
        results['original_hero_filters_retained']=True
        page.locator('[data-camp="all"]').click()
        page.select_option('#model-select',current_model)
        page.select_option('#partition-select','test')
        page.select_option('#volume-kind','原始采集')
        for width,label in [(1512,'desktop'),(1024,'tablet'),(390,'mobile')]:
            page.set_viewport_size({'width':width,'height':1050 if width>500 else 844})
            page.evaluate('window.scrollTo(0,0)')
            page.wait_for_timeout(200)
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'),label+' page overflow'
            page.screenshot(path=str(output/f'research-{label}-first.png'))
            page.screenshot(path=str(output/f'research-{label}-full.png'),full_page=True)
        results['responsive_no_page_overflow']=True
        stamp=page.locator('#research-time').inner_text();page.wait_for_timeout(5500)
        assert page.locator('#research-time').inner_text()!=stamp
        results['live_auto_refresh']=True
        results['javascript_errors']=errors
        assert not errors,errors
        browser.close()
    (output/'research-browser-checks.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(results,ensure_ascii=False))


if __name__=='__main__':main()
