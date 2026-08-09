/* Tab 3: Match Pairs Management Module */
window._modules = window._modules || {};
window._modules.matchPairs = {
  setup() {
    const pairs = Vue.ref([]);
    const selectedPairIds = Vue.ref([]);
    const pairPage = Vue.ref(1); const pairPageSize = 50;
    const pairTotal = Vue.ref(0);
    const pairTotalPages = Vue.computed(() => Math.max(1, Math.ceil(pairTotal.value / pairPageSize)));

    // Filters
    const pairSortBy = Vue.ref('event_similarity');
    const pairSortOrder = Vue.ref('desc');
    const minSimilarity = Vue.ref(0);
    const maxSimilarity = Vue.ref(1);
    const pairRiskLevel = Vue.ref('');
    const pairMatchType = Vue.ref('');
    const pairDomain = Vue.ref('');
    const pairQuery = Vue.ref('');
    const pairTaskId = Vue.ref(null);
    const pairLoading = Vue.ref(false);
    const reportThreshold = Vue.ref(0.5);
    let pairSearchTimer = null;

    // Report progress
    const showReportProgress = Vue.ref(false);
    const reportProgress = Vue.ref({ percent: 0, stage: 'unknown', message: '', logs: [], steps: {} });
    let reportPollTimer = null;

    function debouncePairSearch() {
      clearTimeout(pairSearchTimer);
      pairSearchTimer = setTimeout(() => loadPairs(pairTaskId.value, 1), 300);
    }

    async function loadPairs(taskId, page) {
      if (!taskId) return;
      pairTaskId.value = taskId;
      pairPage.value = page || 1;
      pairLoading.value = true;
      const params = new URLSearchParams({
        page: pairPage.value, page_size: pairPageSize,
        sort_by: pairSortBy.value, sort_order: pairSortOrder.value,
        min_similarity: minSimilarity.value, max_similarity: maxSimilarity.value,
        risk_level: pairRiskLevel.value, match_type: pairMatchType.value,
        domain: pairDomain.value, q: pairQuery.value,
      });
      try {
        const r = await fetch(`/api/tasks/${taskId}/pairs?${params.toString()}`);
        if (!r.ok) { pairs.value = []; pairTotal.value = 0; return; }
        const data = await r.json();
        pairs.value = data.items || [];
        pairTotal.value = data.total;
      } catch(e) { console.error(e); } finally { pairLoading.value = false; }
    }

    function togglePair(pairId) {
      const arr = [...selectedPairIds.value];
      const idx = arr.indexOf(pairId);
      if (idx >= 0) arr.splice(idx, 1); else arr.push(pairId);
      selectedPairIds.value = arr;
    }
    function selectAll() {
      if (selectedPairIds.value.length === pairs.value.length && pairs.value.length > 0) {
        selectedPairIds.value = [];
      } else {
        selectedPairIds.value = pairs.value.map(p => p.pair_id);
      }
    }
    function clearSelection() { selectedPairIds.value = []; }

    async function launchReportAnalysis(taskId) {
      const body = {
        threshold: reportThreshold.value,
        pair_ids: selectedPairIds.value.length > 0 ? selectedPairIds.value : null,
      };
      try {
        const r = await fetch(`/api/tasks/${taskId}/report/async`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
        });
        if (!r.ok) { const e = await r.json(); alert('启动失败: ' + e.detail); return; }
        showReportProgress.value = true;
        startReportPolling(taskId);
      } catch(e) { alert('启动失败: ' + e.message); }
    }

    function startReportPolling(taskId) {
      stopReportPolling();
      reportPollTimer = setInterval(async () => {
        try {
          const r = await fetch(`/api/tasks/${taskId}/report/progress`);
          const data = await r.json();
          reportProgress.value = data;
          if (data.stage === 'done' || data.stage === 'error') stopReportPolling();
        } catch(e) {}
      }, 2000);
    }
    function stopReportPolling() { if (reportPollTimer) { clearInterval(reportPollTimer); reportPollTimer = null; } }
    function closeReportProgress() { showReportProgress.value = false; stopReportPolling(); }

    function riskBadgeClass(level) {
      if (level === '高风险') return 'badge-high'; if (level === '中风险') return 'badge-mid'; return 'badge-low';
    }

    return {
      pairs, selectedPairIds, pairPage, pairTotal, pairTotalPages,
      pairSortBy, pairSortOrder, minSimilarity, maxSimilarity,
      pairRiskLevel, pairMatchType, pairDomain, pairQuery, pairTaskId, reportThreshold,
      loadPairs, debouncePairSearch, togglePair, selectAll, clearSelection, launchReportAnalysis,
      pairLoading,
      showReportProgress, reportProgress, startReportPolling, closeReportProgress,
      riskBadgeClass,
    };
  }
};
