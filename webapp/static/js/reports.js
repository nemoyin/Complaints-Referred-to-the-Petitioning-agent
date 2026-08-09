/* Tab 4: Analysis Reports Module — 9 sub-tabs with data tables */
window._modules = window._modules || {};
window._modules.reports = {
  setup() {
    const reportTaskId = Vue.ref(null);
    const reportSubTab = Vue.ref(1);
    const reportLoading = Vue.ref(false);
    const reportDomainFilter = Vue.ref('');
    const reportDomains = Vue.ref([]);

    // 9 tables data
    const reportTables = Vue.ref({});
    const tableMeta = [
      { id: 1, title: '转化率表', key: 'conversion_rate' },
      { id: 2, title: '转化时间', key: 'time_to_petition' },
      { id: 3, title: '投诉次数', key: 'complaint_counts' },
      { id: 4, title: '年龄分布', key: 'age_distribution' },
      { id: 5, title: '高频词', key: 'top_keywords' },
      { id: 6, title: '登记层级', key: 'registration_level' },
      { id: 7, title: '化解率', key: 'resolution_rate' },
      { id: 8, title: '重复访', key: 'repeat_visits' },
      { id: 9, title: '层级变化', key: 'repeat_level_changes' },
    ];

    async function loadReportData(taskId) {
      reportTaskId.value = taskId;
      reportLoading.value = true;
      try {
        const r = await fetch(`/api/tasks/${taskId}/report/data/enhanced`);
        if (!r.ok) { reportTables.value = {}; reportLoading.value = false; return; }
        const data = await r.json();
        reportTables.value = data;

        // Collect all domain names
        const domains = new Set();
        for (const meta of tableMeta) {
          const rows = data[meta.key];
          if (Array.isArray(rows)) {
            rows.forEach(row => {
              const d = row['诉求类型'] || row['投诉类型'] || '';
              if (d) domains.add(d);
            });
          }
        }
        reportDomains.value = Array.from(domains).sort();
      } catch(e) { console.error(e); } finally { reportLoading.value = false; }
    }

    function getTableData(tableId) {
      const meta = tableMeta.find(t => t.id === tableId);
      if (!meta) return [];
      const data = reportTables.value[meta.key] || [];
      if (!Array.isArray(data)) return [];
      if (reportDomainFilter.value) {
        return data.filter(row => (row['诉求类型'] || row['投诉类型'] || '') === reportDomainFilter.value);
      }
      return data;
    }

    function getTableHeaders(tableId) {
      const data = getTableData(tableId);
      if (data.length === 0) return [];
      return Object.keys(data[0]);
    }

    async function exportPDF(taskId) {
      reportLoading.value = true;
      try {
        const r = await fetch(`/api/tasks/${taskId}/report/pdf`);
        const result = await r.json();
        if (result.pdf_path) {
          window.open('/api/files/' + encodeURIComponent(result.pdf_path), '_blank');
        } else if (result.html_path) {
          window.open('/api/files/' + encodeURIComponent(result.html_path), '_blank');
        } else {
          alert(result.message || 'PDF生成失败');
        }
      } catch(e) { alert('PDF导出失败: ' + e.message); } finally { reportLoading.value = false; }
    }

    return {
      reportTaskId, reportSubTab, reportLoading, reportDomainFilter, reportDomains,
      reportTables, tableMeta, loadReportData, getTableData, getTableHeaders, exportPDF,
    };
  }
};
