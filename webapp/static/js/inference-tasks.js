/* Tab 2: Inference Tasks Module */
window._modules = window._modules || {};
window._modules.inference = {
  setup() {
    const taskList = Vue.ref([]);
    const taskPage = Vue.ref(1); const taskPageSize = 20;
    const taskTotal = Vue.ref(0);
    const taskTotalPages = Vue.computed(() => Math.max(1, Math.ceil(taskTotal.value / taskPageSize)));
    const taskQuery = Vue.ref(''); const taskStatusFilter = Vue.ref('');
    let searchTimer = null;

    const showCreateModal = Vue.ref(false);
    const newTask = Vue.reactive({ name: '投诉转信访分析任务', complaintFile: null, petitionFile: null, modelName: '', uploading: false, running: false, progress: 0, progressMsg: '', error: '', success: false });
    const availableModels = Vue.ref([]);

    const showProgressModal = Vue.ref(false);
    const progressTask = Vue.ref(null);
    const progressData = Vue.ref({ percent: 0, stage: 'unknown', stage_idx: -1, message: '', logs: [], steps: {} });
    const stepOrder = ['recall', 'feature', 'predict', 'report'];
    let progressPollTimer = null;

    async function loadTasks(page) {
      taskPage.value = page;
      const params = new URLSearchParams({ page, page_size: taskPageSize });
      if (taskStatusFilter.value) params.set('status', taskStatusFilter.value);
      if (taskQuery.value) params.set('q', taskQuery.value);
      try {
        const r = await fetch('/api/tasks?' + params.toString());
        const data = await r.json();
        taskList.value = (data.items || []).map(t => ({ ...t, _running: false, _progress: null, _progressMsg: '' }));
        taskTotal.value = data.total;
      } catch(e) { console.error(e); }
    }

    function debounceSearch() { clearTimeout(searchTimer); searchTimer = setTimeout(() => loadTasks(1), 300); }

    async function loadModels() {
      try {
        const r = await fetch('/api/models');
        availableModels.value = await r.json();
      } catch(e) { console.error(e); }
    }

    function openCreateModal() {
      // Reset form
      newTask.name = '投诉转信访分析任务';
      newTask.complaintFile = null;
      newTask.petitionFile = null;
      newTask.modelName = '';
      newTask.uploading = false;
      newTask.error = '';
      newTask.success = false;
      showCreateModal.value = true;
      loadModels();  // Refresh model list
    }

    async function createAndRunInference() {
      if (!newTask.complaintFile || !newTask.petitionFile) { newTask.error = '请选择投诉和信访数据文件'; return; }
      newTask.error = ''; newTask.uploading = true;
      try {
        const taskResp = await fetch('/api/tasks', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: newTask.name, description: '' }) });
        const task = await taskResp.json(); const taskId = task.id;
        for (const [type, file] of [['complaint', newTask.complaintFile], ['petition', newTask.petitionFile]]) {
          const form = new FormData(); form.append('file', file);
          await fetch(`/api/tasks/${taskId}/datasets/${type}`, { method: 'POST', body: form });
        }
        newTask.uploading = false;
        const inferResp = await fetch(`/api/tasks/${taskId}/inference/async`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model_name: newTask.modelName || '' }),
        });
        if (!inferResp.ok) { const e = await inferResp.json(); throw new Error(e.detail); }
        const fakeTask = { id: taskId, name: newTask.name, _running: true };
        showCreateModal.value = false;
        openProgressModal(fakeTask);
        loadTasks(1);
      } catch(e) { newTask.uploading = false; newTask.error = e.message; }
    }

    async function runInferenceFull(task) {
      task._running = true; task._progress = 0; task._progressMsg = '启动中...';
      try {
        const resp = await fetch(`/api/tasks/${task.id}/inference/async`, { method: 'POST' });
        if (!resp.ok) { const e = await resp.json(); throw new Error(e.detail); }
        if (progressTask.value?.id !== task.id || !showProgressModal.value) openProgressModal(task);
        const lt = taskList.value.find(t => t.id === task.id); if (lt) lt._running = true;
      } catch(e) { task._running = false; task._progressMsg = '失败: ' + e.message; }
    }

    async function deleteTask(task) {
      if (!confirm(`确定删除任务 #${task.id} "${task.name}"？`)) return;
      try { await fetch(`/api/tasks/${task.id}`, { method: 'DELETE' }); loadTasks(taskPage.value); } catch(e) { alert('删除失败'); }
    }

    function openProgressModal(task) {
      progressTask.value = task;
      progressData.value = { percent: 0, stage: 'unknown', stage_idx: -1, message: '', logs: [], steps: {} };
      showProgressModal.value = true;
      startProgressPolling(task.id);
    }
    function closeProgressModal() { showProgressModal.value = false; stopProgressPolling(); progressTask.value = null; }
    function retryInference(task) { closeProgressModal(); runInferenceFull(task); }

    function startProgressPolling(taskId) {
      stopProgressPolling();
      progressPollTimer = setInterval(async () => {
        try {
          const r = await fetch(`/api/tasks/${taskId}/progress`);
          const data = await r.json();
          progressData.value = data;
          Vue.nextTick(() => { const panel = document.querySelector('.log-panel'); if (panel) panel.scrollTop = panel.scrollHeight; });
          if (data.stage === 'done' || data.stage === 'error') {
            const task = taskList.value.find(t => t.id === taskId);
            if (task) { task._running = false; if (data.stage === 'done') task.status = 'inferred'; }
          }
        } catch(e) {}
      }, 1500);
    }
    function stopProgressPolling() { if (progressPollTimer) { clearInterval(progressPollTimer); progressPollTimer = null; } }

    function statusLabel(s) {
      const labels = { created: '已创建', data_uploaded: '已上传数据', recalled: '已召回', trained: '已训练', inferred: '已推理', reported: '已生成报告' };
      return labels[s] || s;
    }
    function formatStatusClass(s) { return 'badge-' + s; }

    return { taskList, taskPage, taskTotal, taskTotalPages, taskQuery, taskStatusFilter, loadTasks, debounceSearch,
      showCreateModal, newTask, availableModels, loadModels, openCreateModal, createAndRunInference, runInferenceFull, deleteTask,
      showProgressModal, progressTask, progressData, stepOrder, openProgressModal, closeProgressModal, retryInference,
      statusLabel, formatStatusClass };
  }
};
