/* Tab 5: Model Management Module — enhanced with evaluation + single prediction */
window._modules = window._modules || {};
window._modules.models = {
  setup() {
    const availableModels = Vue.ref([]);
    const allTasks = Vue.ref([]);
    const showTrainModal = Vue.ref(false);
    const trainForm = Vue.reactive({ file: null, taskId: '', training: false, statusMsg: '', statusType: 'info' });

    // Model evaluation
    const evalModelName = Vue.ref('');
    const evalLoading = Vue.ref(false);
    const evalResult = Vue.ref(null);
    const showEvalPanel = Vue.ref(false);

    // Single prediction
    const predictText = Vue.ref('');
    const predictModel = Vue.ref('');
    const predictLoading = Vue.ref(false);
    const predictResult = Vue.ref(null);

    async function loadModels() {
      try { const r = await fetch('/api/models'); availableModels.value = await r.json(); } catch(e) {}
    }
    async function loadAllTasks() {
      try { const r = await fetch('/api/tasks?page_size=100'); const data = await r.json(); allTasks.value = data.items || []; } catch(e) {}
    }

    async function startTraining() {
      if (!trainForm.file || !trainForm.taskId) return;
      trainForm.training = true; trainForm.statusMsg = '正在上传标注文件和训练...'; trainForm.statusType = 'info';
      try {
        const form = new FormData(); form.append('file', trainForm.file);
        const uR = await fetch(`/api/tasks/${trainForm.taskId}/datasets/labels`, { method: 'POST', body: form });
        if (!uR.ok) { const e = await uR.json(); throw new Error(e.detail); }
        const tR = await fetch(`/api/tasks/${trainForm.taskId}/train`, { method: 'POST' });
        if (!tR.ok) { const e = await tR.json(); throw new Error(e.detail); }
        trainForm.statusMsg = '训练完成！模型已保存。'; trainForm.statusType = 'success'; trainForm.training = false;
        loadModels();
      } catch(e) { trainForm.training = false; trainForm.statusMsg = '训练失败: ' + e.message; trainForm.statusType = 'error'; }
    }

    async function evaluateModel() {
      if (!evalModelName.value) evalModelName.value = availableModels.value[0]?.name || '';
      evalLoading.value = true; evalResult.value = null; showEvalPanel.value = true;
      try {
        const r = await fetch(`/api/models/${evalModelName.value}/evaluation`);
        evalResult.value = await r.json();
        if (evalResult.value.roc_data) drawROC();
      } catch(e) { evalResult.value = { error: e.message }; } finally { evalLoading.value = false; }
    }

    function drawROC() {
      Vue.nextTick(() => {
        const canvas = document.getElementById('roc-canvas');
        if (!canvas || !evalResult.value?.roc_data) return;
        const ctx = canvas.getContext('2d');
        const dpr = window.devicePixelRatio || 1;
        const w = canvas.width, h = canvas.height;
        canvas.width = w * dpr; canvas.height = h * dpr;
        canvas.style.width = w + 'px'; canvas.style.height = h + 'px';
        ctx.scale(dpr, dpr);
        ctx.clearRect(0, 0, w, h);
        // Grid
        ctx.strokeStyle = '#e5e7eb'; ctx.lineWidth = 0.5;
        for (let i = 0; i <= 5; i++) { ctx.beginPath(); ctx.moveTo(40, 20 + i * (h - 60) / 5); ctx.lineTo(w - 20, 20 + i * (h - 60) / 5); ctx.stroke(); }
        for (let i = 0; i <= 5; i++) { ctx.beginPath(); ctx.moveTo(40 + i * (w - 60) / 5, 20); ctx.lineTo(40 + i * (w - 60) / 5, h - 40); ctx.stroke(); }
        // Diagonal
        ctx.strokeStyle = '#9ca3af'; ctx.setLineDash([5, 5]); ctx.beginPath(); ctx.moveTo(40, h - 40); ctx.lineTo(w - 20, 20); ctx.stroke(); ctx.setLineDash([]);
        // Labels
        ctx.fillStyle = '#6b7280'; ctx.font = '10px sans-serif'; ctx.textAlign = 'center';
        ctx.fillText('FPR', w / 2, h - 5);
        ctx.save(); ctx.translate(12, h / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('TPR', 0, 0); ctx.restore();
        // ROC curve
        const { fpr, tpr } = evalResult.value.roc_data;
        if (!fpr || !tpr || fpr.length < 2) return;
        ctx.strokeStyle = '#2563eb'; ctx.lineWidth = 2;
        ctx.beginPath();
        for (let i = 0; i < fpr.length; i++) {
          const x = 40 + fpr[i] * (w - 60); const y = h - 40 - tpr[i] * (h - 60);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
        // AUC label
        const m = evalResult.value.metrics;
        ctx.fillStyle = '#1f2937'; ctx.font = 'bold 14px sans-serif';
        ctx.fillText(`AUC = ${m?.auc || 'N/A'}`, w / 2, 35);
      });
    }

    async function predictSingle() {
      if (!predictText.value) return;
      predictLoading.value = true; predictResult.value = null;
      try {
        const r = await fetch('/api/predict/single', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ complaint_text: predictText.value, model_name: predictModel.value }),
        });
        predictResult.value = await r.json();
      } catch(e) { predictResult.value = { error: e.message }; } finally { predictLoading.value = false; }
    }

    function downloadTemplate() {
      const t = "complaint_id,petition_id,label\nC001,P001,1\nC002,P002,0\n";
      const blob = new Blob(["﻿" + t], { type: 'text/csv;charset=utf-8;' });
      const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = '标注样本模板.csv'; a.click(); URL.revokeObjectURL(a.href);
    }

    return {
      availableModels, allTasks, showTrainModal, trainForm, loadModels, loadAllTasks, startTraining, downloadTemplate,
      evalModelName, evalLoading, evalResult, showEvalPanel, evaluateModel, drawROC,
      predictText, predictModel, predictLoading, predictResult, predictSingle,
    };
  }
};
