"""Build self-contained HTML report with embedded data"""
import json
import pandas as pd

DATA_DIR = r"E:\mysql\专项数据分析\投诉转信访0620"

# Load latest data
df = pd.read_csv(f'{DATA_DIR}/data/07_matched_pairs.csv')
with open(f'{DATA_DIR}/data/08_report_data.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# Update with BGE results
data['total_matches'] = len(df)
if 'risk_level' in df.columns:
    data['risk'] = {str(k): int(v) for k, v in df['risk_level'].value_counts().items()}
if 'match_type' in df.columns:
    data['match_type'] = {str(k): int(v) for k, v in df['match_type'].value_counts().items()}

# Update domains from BGE results
if 'petition_category' in df.columns:
    domains = df['petition_category'].fillna('其他').apply(lambda x: str(x).split('_')[0] if '_' in str(x) else '其他')
    data['domain'] = {str(k): int(v) for k, v in domains.value_counts().to_dict().items()}

# Update cycle from BGE results
if 'days_diff' in df.columns:
    days = df['days_diff'].dropna()
    data['cycle'] = {
        'bins': ['30-60', '60-90', '90-180', '180-270', '270-360'],
        'counts': [
            int(((days > 30) & (days <= 60)).sum()),
            int(((days > 60) & (days <= 90)).sum()),
            int(((days > 90) & (days <= 180)).sum()),
            int(((days > 180) & (days <= 270)).sum()),
            int(((days > 270) & (days <= 360)).sum()),
        ],
        'median': float(days.median()),
        'mean': float(days.mean()),
        'p25': float(days.quantile(0.25)),
        'p75': float(days.quantile(0.75)),
    }

# Save updated JSON
with open(f'{DATA_DIR}/data/08_report_data.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

json_str = json.dumps(data, ensure_ascii=False)

html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>投诉转信访数据分析报告</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.6.0/dist/echarts.min.js"></script>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:"Microsoft YaHei","PingFang SC",sans-serif;background:#0f1923;color:#e0e0e0}}
.header{{background:linear-gradient(135deg,#1a365d 0%,#0d4f8b 50%,#1a365d 100%);padding:32px 40px;text-align:center;border-bottom:3px solid #3182ce}}
.header h1{{font-size:32px;font-weight:700;margin-bottom:8px}}
.header .subtitle{{font-size:14px;opacity:0.7}}
.dashboard{{max-width:1400px;margin:0 auto;padding:24px}}
.summary-cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:24px}}
.card{{background:#1a2d3d;border-radius:12px;padding:20px;border:1px solid #2d4a5e;transition:transform .2s}}
.card:hover{{transform:translateY(-2px)}}
.card-value{{font-size:36px;font-weight:700;color:#63b3ed;margin-bottom:4px}}
.card-label{{font-size:13px;color:#8899aa}}
.row{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px}}
.row.single{{grid-template-columns:1fr}}
.chart-box{{background:#1a2d3d;border-radius:12px;padding:16px;border:1px solid #2d4a5e}}
.chart-box h3{{font-size:15px;margin-bottom:12px;color:#a0c4e8;font-weight:600}}
.chart{{width:100%;height:380px}}
.chart.tall{{height:450px}}
.footer{{text-align:center;padding:24px;color:#667;font-size:12px}}
</style>
</head>
<body>
<div class="header">
<h1>投诉 → 信访 转化数据分析报告</h1>
<div class="subtitle">数据来源：2022-2026年12345投诉数据 × 2023-2026年信访数据 | BGE-small特征 + XGBoost | 生成时间：2026-06-21</div>
</div>
<div class="dashboard">
<div class="summary-cards">
<div class="card"><div class="card-value" id="v-complaints">-</div><div class="card-label">全量投诉记录（排重后）</div></div>
<div class="card"><div class="card-value" id="v-petitions">-</div><div class="card-label">全量信访记录</div></div>
<div class="card"><div class="card-value" id="v-matches">-</div><div class="card-label">预测匹配对</div></div>
<div class="card"><div class="card-value" id="v-median">-</div><div class="card-label">转化中位周期（天）</div></div>
</div>
<div class="row">
<div class="chart-box"><h3>匹配对领域分布</h3><div class="chart" id="chart-domain"></div></div>
<div class="chart-box"><h3>投诉→信访 转化周期分布</h3><div class="chart" id="chart-cycle"></div></div>
</div>
<div class="row">
<div class="chart-box"><h3>每个信访对应的投诉次数 (N)</h3><div class="chart" id="chart-ntimes"></div></div>
<div class="chart-box"><h3>投诉N天后转为信访</h3><div class="chart" id="chart-ndays"></div></div>
</div>
<div class="row single">
<div class="chart-box"><h3>高频涉事企业 TOP-15</h3><div class="chart tall" id="chart-companies"></div></div>
</div>
<div class="row">
<div class="chart-box"><h3>匹配对风险等级分布</h3><div class="chart" id="chart-risk"></div></div>
<div class="chart-box"><h3>匹配召回路径分布</h3><div class="chart" id="chart-matchtype"></div></div>
</div>
</div>
<div class="footer">投诉转信访数据分析系统 | 政府治理数据支撑</div>
<script>
var DATA = {json_str};

function fmt(n){{return n.toLocaleString("zh-CN")}}

(function(){{
var d=DATA;
document.getElementById("v-complaints").textContent=fmt(d.total_complaints_dedup);
document.getElementById("v-petitions").textContent=fmt(d.total_petitions);
document.getElementById("v-matches").textContent=fmt(d.total_matches);
document.getElementById("v-median").textContent=d.cycle.median.toFixed(0)+"天";

var c1=echarts.init(document.getElementById("chart-domain"));
var dd=Object.entries(d.domain).sort(function(a,b){{return b[1]-a[1]}}).slice(0,8);
var others=Object.entries(d.domain).sort(function(a,b){{return b[1]-a[1]}}).slice(8).reduce(function(s,x){{return s+x[1]}},0);
dd.push(["其他",others]);
c1.setOption({{tooltip:{{trigger:"item",formatter:"{{b}}: {{c}} ({{d}}%)"}},series:[{{type:"pie",radius:["40%","75%"],center:["50%","50%"],itemStyle:{{borderRadius:6,borderColor:"#1a2d3d",borderWidth:3}},label:{{color:"#a0b8cc",formatter:"{{b}}\\n{{d}}%"}},data:dd.map(function(x){{return{{name:x[0],value:x[1]}}}})}}],backgroundColor:"transparent"}});

var c2=echarts.init(document.getElementById("chart-cycle"));
c2.setOption({{tooltip:{{trigger:"axis"}},xAxis:{{type:"category",data:d.cycle.bins,axisLine:{{lineStyle:{{color:"#3d5a6e"}}}},axisLabel:{{color:"#8899aa"}}}},yAxis:{{type:"value",axisLabel:{{color:"#8899aa"}},splitLine:{{lineStyle:{{color:"#1e3545"}}}}}},series:[{{type:"bar",data:d.cycle.counts,barWidth:"60%",itemStyle:{{color:new echarts.graphic.LinearGradient(0,0,0,1,[{{offset:0,color:"#63b3ed"}},{{offset:1,color:"#2b6cb0"}}]),borderRadius:[8,8,0,0]}},markLine:{{data:[{{name:"中位数",xAxis:"60-90",label:{{formatter:"中位: "+d.cycle.median.toFixed(0)+"天",color:"#fc8181"}}}}],lineStyle:{{color:"#fc8181",type:"dashed"}}}}}}],backgroundColor:"transparent"}});

var c3=echarts.init(document.getElementById("chart-ntimes"));
var nd=Object.entries(d.n_distribution).sort(function(a,b){{return parseInt(a[0])-parseInt(b[0])}});
c3.setOption({{tooltip:{{trigger:"axis"}},xAxis:{{type:"category",data:nd.map(function(x){{return"N="+x[0]}}),axisLabel:{{color:"#8899aa",rotate:45}},axisLine:{{lineStyle:{{color:"#3d5a6e"}}}}}},yAxis:{{type:"value",axisLabel:{{color:"#8899aa"}},splitLine:{{lineStyle:{{color:"#1e3545"}}}}}},series:[{{type:"bar",data:nd.map(function(x){{return x[1]}}),itemStyle:{{color:new echarts.graphic.LinearGradient(0,0,0,1,[{{offset:0,color:"#68d391"}},{{offset:1,color:"#38a169"}}]),borderRadius:[8,8,0,0]}}}}],backgroundColor:"transparent"}});

var c4=echarts.init(document.getElementById("chart-ndays"));
var nyd=Object.entries(d.ndays);
c4.setOption({{tooltip:{{trigger:"axis"}},xAxis:{{type:"category",data:nyd.map(function(x){{return x[0]}}),axisLabel:{{color:"#8899aa"}},axisLine:{{lineStyle:{{color:"#3d5a6e"}}}}}},yAxis:{{type:"value",axisLabel:{{color:"#8899aa"}},splitLine:{{lineStyle:{{color:"#1e3545"}}}}}},series:[{{type:"bar",data:nyd.map(function(x){{return x[1]}}),itemStyle:{{color:new echarts.graphic.LinearGradient(0,0,0,1,[{{offset:0,color:"#f6ad55"}},{{offset:1,color:"#dd6b20"}}]),borderRadius:[8,8,0,0]}},label:{{show:true,position:"top",color:"#a0b8cc"}}}}],backgroundColor:"transparent"}});

var c5=echarts.init(document.getElementById("chart-companies"));
var cd=Object.entries(d.top_companies).sort(function(a,b){{return a[1]-b[1]}});
c5.setOption({{tooltip:{{trigger:"axis"}},grid:{{left:10,right:60,containLabel:true}},xAxis:{{type:"value",axisLabel:{{color:"#8899aa"}},splitLine:{{lineStyle:{{color:"#1e3545"}}}}}},yAxis:{{type:"category",data:cd.map(function(x){{return x[0].length>25?x[0].slice(0,25)+"...":x[0]}}),inverse:true,axisLabel:{{color:"#8899aa",fontSize:11}},axisLine:{{lineStyle:{{color:"#3d5a6e"}}}}}},series:[{{type:"bar",data:cd.map(function(x){{return x[1]}}),itemStyle:{{color:new echarts.graphic.LinearGradient(0,0,1,0,[{{offset:0,color:"#9f7aea"}},{{offset:1,color:"#6b46c1"}}]),borderRadius:[0,6,6,0]}}}}],backgroundColor:"transparent"}});

if(Object.keys(d.risk||{{}}).length>0){{var c6=echarts.init(document.getElementById("chart-risk"));c6.setOption({{tooltip:{{trigger:"item"}},series:[{{type:"pie",radius:"70%",data:Object.entries(d.risk).map(function(x){{return{{name:x[0],value:x[1]}}}}),itemStyle:{{borderRadius:4,borderColor:"#1a2d3d",borderWidth:2}},label:{{color:"#a0b8cc",formatter:"{{b}}\\n{{d}}%"}}}}],backgroundColor:"transparent"}})}}

if(Object.keys(d.match_type||{{}}).length>0){{var c7=echarts.init(document.getElementById("chart-matchtype"));c7.setOption({{tooltip:{{trigger:"item"}},series:[{{type:"pie",radius:"70%",data:Object.entries(d.match_type).map(function(x){{return{{name:x[0].replace("exact_company","精确企业").replace("fuzzy_company","模糊企业").replace("address_exact","精确地址").replace("address_fuzzy","模糊地址"),value:x[1]}}}}),itemStyle:{{borderRadius:4,borderColor:"#1a2d3d",borderWidth:2}},label:{{color:"#a0b8cc",formatter:"{{b}}\\n{{d}}%"}}}}],backgroundColor:"transparent"}})}}

window.addEventListener("resize",function(){{["chart-domain","chart-cycle","chart-ntimes","chart-ndays","chart-companies","chart-risk","chart-matchtype"].forEach(function(id){{var i=echarts.getInstanceByDom(document.getElementById(id));if(i)i.resize()}})}});
}})();
</script>
</body>
</html>'''

out_path = f'{DATA_DIR}/outputs/可视化分析报告.html'
with open(out_path, 'w', encoding='utf-8') as f:
    f.write(html)
print(f'HTML written: {out_path}')
print(f'Size: {len(html):,} bytes')
