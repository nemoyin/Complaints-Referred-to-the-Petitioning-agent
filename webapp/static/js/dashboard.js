/* Tab 1: Dashboard Module */
window._modules = window._modules || {};
window._modules.dashboard = {
  setup() {
    const dash = Vue.ref({ total_tasks: 0, total_complaints: 0, total_petitions: 0, total_candidate_pairs: 0, total_matches: 0, task_status_counts: {}, recent_tasks: [] });

    async function load() {
      try {
        const r = await fetch('/api/dashboard');
        dash.value = await r.json();
      } catch(e) { console.error(e); }
    }

    return { dash, loadDashboard: load };
  }
};
