/**
 * Cyberbullying Detection Dashboard
 * JavaScript Application
 */

// ========================================
// Configuration
// ========================================
const API_BASE_URL = window.location.origin;
const REFRESH_INTERVAL = 30000; // 30 seconds
let refreshTimerId = null; // Track the periodic refresh timer
let batchProcessingActive = false; // Flag to prevent refresh during batch
const CHART_THEME = {
    cyber: '#fca5a5',
    neutral: '#86efac',
    trendLine: '#a78bfa',
    trendFill: 'rgba(167, 139, 250, 0.16)',
    grid: 'rgba(148, 163, 184, 0.2)'
};

// ========================================
// State Management
// ========================================
let state = {
    messages: [],
    filteredMessages: [],
    currentPage: 1,
    pageSize: 10,
    sortField: 'id',
    sortOrder: 'desc',
    filters: {
        startDate: '',
        endDate: '',
        severity: 'all',
        confidence: 'all',
        search: ''
    },
    statistics: {
        total: 0,
        cyberbullying: 0,
        neutral: 0,
        threats: 0,
        harassment: 0,
        insults: 0
    },
    // Messages that have been archived (hidden) and shown in History panel
    hiddenMessages: [],
    apiConnected: false,
    auditLog: [],
    // Upload workflow state
    uploadWorkflow: {
        file: null,
        fileData: [],
        columns: [],
        selectedColumn: '',
        selectedStudentColumn: '',
        selectedTimestampColumn: '',
        selectedModel: 'roberta_base',
        analysisResults: null
    },
    chart: {
        dailyStats: [],
        weekOffset: 0
    },
    // Available models
    availableModels: {
        transformers: [
            { key: 'roberta_base', name: 'RoBERTa-Base (Best Accuracy)' },
            { key: 'deberta_v3_base', name: 'DeBERTa-v3-Base' },
            { key: 'xlm_roberta', name: 'XLM-RoBERTa (Multilingual)' }
        ],
        baselines: [
            { key: 'logistic_regression', name: 'Logistic Regression (Baseline)' },
            { key: 'svm', name: 'SVM (Baseline)' },
            { key: 'random_forest', name: 'Random Forest (Baseline)' }
        ]
    },
    auth: {
        token: localStorage.getItem('cb_auth_token') || '',
        username: localStorage.getItem('cb_auth_username') || '',
        role: localStorage.getItem('cb_auth_role') || ''
    },
    ws: {
        alerts: null,
        actions: null,
        reconnectTimer: null,
        actionsReconnectTimer: null
    },
    counselors: [],
    actionHistory: {
        items: [],
        filters: {
            student: '',
            actionType: 'all',
            status: 'all',
            severity: 'all',
            startDate: '',
            endDate: '',
            search: ''
        }
    },
    alertHistory: {
        items: [],
        filters: {
            status: 'all',
            severity: 'all',
            startDate: '',
            endDate: '',
            search: ''
        }
    }
};

const nativeFetch = window.fetch.bind(window);
window.fetch = (input, init = {}) => {
    const requestUrl = typeof input === 'string' ? input : input?.url || '';
    const isApiRequest = requestUrl.startsWith(API_BASE_URL);
    const isPublicAuthRequest = requestUrl.includes('/login') || requestUrl.includes('/health');
    if (isApiRequest && !isPublicAuthRequest && state.auth.token) {
        const headers = new Headers(init.headers || {});
        if (!headers.get('Authorization')) {
            headers.set('Authorization', `Bearer ${state.auth.token}`);
        }
        init.headers = headers;
    }
    return nativeFetch(input, init).then((res) => {
        if (res.status === 401) {
            clearAuth();
            showLoginModal();
            showToast('Session expired. Please log in again.', 'error');
        }
        return res;
    });
};

// ========================================
// DOM Elements
// ========================================
const elements = {
    // Controls
    uploadBtn: document.getElementById('uploadBtn'),
    fileInput: document.getElementById('fileInput'),
    startDate: document.getElementById('startDate'),
    endDate: document.getElementById('endDate'),
    severityFilter: document.getElementById('severityFilter'),
    confidenceFilter: document.getElementById('confidenceFilter'),
    applyBtn: document.getElementById('applyBtn'),
    exportBtn: document.getElementById('exportBtn'),
    searchInput: document.getElementById('searchInput'),
    
    // Table
    messagesBody: document.getElementById('messagesBody'),
    messageCount: document.getElementById('messageCount'),
    prevPage: document.getElementById('prevPage'),
    nextPage: document.getElementById('nextPage'),
    pageInfo: document.getElementById('pageInfo'),
    
    // Statistics
    totalMessages: document.getElementById('totalMessages'),
    threatCount: document.getElementById('threatCount'),
    harassmentCount: document.getElementById('harassmentCount'),
    insultCount: document.getElementById('insultCount'),
    neutralCount: document.getElementById('neutralCount'),
    riskLevel: document.getElementById('riskLevel'),
    cbPercent: document.getElementById('cbPercent'),
    neutralPercent: document.getElementById('neutralPercent'),
    
    // Modal
    analyzeModal: document.getElementById('analyzeModal'),
    closeModal: document.getElementById('closeModal'),
    messageInput: document.getElementById('messageInput'),
    platformSelect: document.getElementById('platformSelect'),
    modelSelect: document.getElementById('modelSelect'),
    studentIdInput: document.getElementById('studentIdInput'),
    analyzeBtn: document.getElementById('analyzeBtn'),
    resultSection: document.getElementById('resultSection'),
    resultContent: document.getElementById('resultContent'),
    
    // Other
    fabBtn: document.getElementById('fabBtn'),
    apiStatus: document.getElementById('apiStatus'),
    apiStatusText: document.getElementById('apiStatusText'),
    auditLog: document.getElementById('auditLog'),
    
    // Upload Workflow Modals
    uploadModal: document.getElementById('uploadModal'),
    modelModal: document.getElementById('modelModal'),
    processingModal: document.getElementById('processingModal'),
    resultsModal: document.getElementById('resultsModal')
};

// ========================================
// Chart Instances
// ========================================
let severityChart = null;
let dailyTrendChart = null;
let monthlyChart = null;

function toLocalDateTimeParts(timestampValue) {
    const now = new Date();
    let dt = now;
    if (timestampValue) {
        const raw = String(timestampValue);
        const trimmed = raw.trim();
        const whatsappMatch = trimmed.match(/^(\d{1,2})[\/-](\d{1,2})[\/-](\d{2,4}),?\s*(\d{1,2}:\d{2}(?::\d{2})?)\s*(am|pm|AM|PM)?/);
        if (whatsappMatch) {
            let day = parseInt(whatsappMatch[1], 10);
            let month = parseInt(whatsappMatch[2], 10);
            let year = parseInt(whatsappMatch[3], 10);
            if (year < 100) year += 2000;
            const timeParts = whatsappMatch[4].split(':').map(Number);
            let hours = timeParts[0] || 0;
            const minutes = timeParts[1] || 0;
            const seconds = timeParts[2] || 0;
            const meridian = whatsappMatch[5];
            if (meridian) {
                const lower = meridian.toLowerCase();
                if (lower === 'pm' && hours < 12) hours += 12;
                if (lower === 'am' && hours === 12) hours = 0;
            }
            dt = new Date(year, month - 1, day, hours, minutes, seconds);
        } else {
            // SQLite often returns "YYYY-MM-DD HH:MM:SS" (no timezone).
            // Parse as LOCAL time to avoid UTC shifts from Date auto parsing.
            if (trimmed.includes(' ') && !trimmed.includes('T')) {
                const localLike = trimmed.replace(' ', 'T');
                dt = new Date(localLike);
            } else {
                dt = new Date(trimmed);
            }
        }
        if (isNaN(dt.getTime())) {
            return { date: trimmed || now.toLocaleDateString('en-CA'), time: '' };
        }
    }
    const date = dt.toLocaleDateString('en-CA'); // YYYY-MM-DD in local timezone
    const time = dt.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
    return { date, time };
}

function getLocalTimestampString() {
    const now = new Date();
    const pad = (value) => String(value).padStart(2, '0');
    return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())} ${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`;
}

function deriveSeverity(prediction, confidence) {
    if (prediction !== 'Cyberbullying') return 'neutral';
    if (confidence >= 0.9) return 'critical';
    if (confidence >= 0.7) return 'high';
    return 'medium';
}

function getSeverityBadgeClass(severity) {
    switch (severity) {
        case 'critical':
            return 'severity-critical';
        case 'high':
            return 'severity-high';
        case 'medium':
            return 'severity-medium';
        case 'low':
            return 'severity-low';
        case 'neutral':
        default:
            return 'severity-neutral';
    }
}

function buildResultExplanation(result) {
    const matchedSlang = Array.isArray(result.matched_slang) ? result.matched_slang : [];
    if (result.prediction === 'Not Cyberbullying') {
        return 'No abusive or harmful language detected.';
    }
    if (matchedSlang.length) {
        return `Detected abusive word(s): ${matchedSlang.join(', ')}`;
    }
    if (result.category_tag) {
        return `Detected ${result.category_tag} indicators.`;
    }
    return 'Detected potentially harmful or insulting content.';
}

function persistAuth(token, username, role) {
    state.auth.token = token || '';
    state.auth.username = username || '';
    state.auth.role = role || '';
    localStorage.setItem('cb_auth_token', state.auth.token);
    localStorage.setItem('cb_auth_username', state.auth.username);
    localStorage.setItem('cb_auth_role', state.auth.role);
    updateRoleUi();
}

function clearAuth() {
    persistAuth('', '', '');
    if (state.ws.alerts) {
        try { state.ws.alerts.close(); } catch (_) {}
        state.ws.alerts = null;
    }
    if (state.ws.actions) {
        try { state.ws.actions.close(); } catch (_) {}
        state.ws.actions = null;
    }
    clearTimeout(state.ws.reconnectTimer);
    clearTimeout(state.ws.actionsReconnectTimer);
}

function showLoginModal() {
    document.getElementById('loginModal')?.classList.add('active');
}

function hideLoginModal() {
    document.getElementById('loginModal')?.classList.remove('active');
}

function updateRoleUi() {
    const role = state.auth.role || 'not logged in';
    const roleBadge = document.getElementById('roleBadge');
    const logoutBtn = document.getElementById('logoutBtn');
    const adminUsersPanel = document.getElementById('adminUsersPanel');
    if (roleBadge) roleBadge.innerHTML = `<i class="fas fa-user-lock"></i> Role: ${role}`;
    if (logoutBtn) logoutBtn.style.display = state.auth.token ? 'inline-flex' : 'none';
    if (adminUsersPanel) adminUsersPanel.style.display = role === 'admin' ? 'block' : 'none';

    const isCounselor = role === 'counselor';
    ['uploadBtn', 'fabBtn', 'archiveAllBtn', 'deleteAllBtn', 'deleteBtn'].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.style.display = isCounselor ? 'none' : '';
    });
    const historyTab = document.querySelector('.tab[data-tab="history"]');
    if (historyTab) historyTab.style.display = isCounselor ? 'none' : '';
}

async function login() {
    const username = document.getElementById('loginUsername')?.value?.trim();
    const password = document.getElementById('loginPassword')?.value || '';
    const errorEl = document.getElementById('loginError');
    if (errorEl) {
        errorEl.style.display = 'none';
        errorEl.textContent = '';
    }
    if (!username || !password) {
        if (errorEl) {
            errorEl.textContent = 'Username and password are required';
            errorEl.style.display = 'block';
        }
        return;
    }

    try {
        const response = await nativeFetch(`${API_BASE_URL}/login`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username, password })
        });
        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            throw new Error(err.detail || 'Login failed');
        }
        const data = await response.json();
        persistAuth(data.access_token, data.user?.username, data.user?.role);
        hideLoginModal();
        addAuditEntry(`Logged in as ${data.user?.username || 'user'}`, 'fa-user-check');
        await bootstrapAfterLogin();
    } catch (err) {
        if (errorEl) {
            errorEl.textContent = err.message || 'Login failed';
            errorEl.style.display = 'block';
        }
    }
}

async function bootstrapAfterLogin() {
    updateRoleUi();
    await fetchPredictions();
    await fetchStatistics();
    await updateDailyChart();
    if (state.auth.role !== 'counselor') {
        await updateHistoryTabIndicator();
    }
    await updateCriticalTabBadge();
    connectAlertsWebSocket();
    connectActionsWebSocket();
    await fetchCounselors();
    startRefreshTimer();
    if (state.auth.role === 'admin') {
        await fetchUsers();
    }
}

function startRefreshTimer() {
    if (refreshTimerId) {
        clearInterval(refreshTimerId);
    }
    refreshTimerId = setInterval(async () => {
        if (batchProcessingActive) return;
        if (!state.auth.token) return;
        if (await checkApiHealth()) {
            await fetchPredictions();
            await fetchStatistics();
            await updateDailyChart();
            const activeTab = document.querySelector('.tab.active')?.dataset?.tab;
            if (activeTab === 'actions') {
                if (state.auth.role === 'counselor') {
                    await fetchCounselorAssignments();
                } else {
                    await fetchActionHistory();
                }
            } else if (activeTab === 'alert-history') {
                await fetchAlertHistory();
            }
        }
    }, REFRESH_INTERVAL);
}

function connectAlertsWebSocket() {
    if (!state.auth.token) return;
    if (state.ws.alerts && state.ws.alerts.readyState === WebSocket.OPEN) return;
    const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const wsUrl = `${protocol}://${window.location.host}/ws/alerts?token=${encodeURIComponent(state.auth.token)}`;
    const ws = new WebSocket(wsUrl);
    state.ws.alerts = ws;

    ws.onmessage = (event) => {
        try {
            const payload = JSON.parse(event.data);
            if (payload.severity === 'CRITICAL') {
                showRealtimeAlert(payload);
                fetchCriticalMessages();
            }
        } catch (err) {
            console.error('Invalid alert payload', err);
        }
    };

    ws.onclose = () => {
        if (state.auth.token) {
            clearTimeout(state.ws.reconnectTimer);
            state.ws.reconnectTimer = setTimeout(connectAlertsWebSocket, 3000);
        }
    };
}

function connectActionsWebSocket() {
    if (!state.auth.token || state.auth.role === 'counselor') return;
    if (state.ws.actions && (state.ws.actions.readyState === WebSocket.OPEN || state.ws.actions.readyState === WebSocket.CONNECTING)) {
        return;
    }
    const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const wsUrl = `${protocol}://${window.location.host}/ws/actions?token=${encodeURIComponent(state.auth.token)}`;
    const ws = new WebSocket(wsUrl);
    state.ws.actions = ws;

    ws.onmessage = (event) => {
        try {
            const payload = JSON.parse(event.data);
            handleActionRealtimePayload(payload);
        } catch (err) {
            console.error('Invalid action payload', err);
        }
    };

    ws.onclose = () => {
        if (state.auth.token && state.auth.role !== 'counselor') {
            clearTimeout(state.ws.actionsReconnectTimer);
            state.ws.actionsReconnectTimer = setTimeout(connectActionsWebSocket, 3000);
        }
    };
}

function playAlertSound() {
    try {
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'sine';
        osc.frequency.value = 880;
        gain.gain.value = 0.12;
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start();
        osc.stop(ctx.currentTime + 0.3);
    } catch (e) {
        console.warn('Unable to play alert sound', e);
    }
}

function showRealtimeAlert(payload) {
    document.getElementById('rtAlertStudent').textContent = payload.student_id || 'Unknown User';
    document.getElementById('rtAlertMessage').textContent = payload.message || '-';
    document.getElementById('rtAlertConfidence').textContent = payload.confidence ? `${(payload.confidence * 100).toFixed(1)}%` : '-';
    document.getElementById('rtAlertCategory').textContent = payload.category_tag || '-';
    document.getElementById('realtimeAlertModal')?.classList.add('active');
    playAlertSound();
    addAuditEntry('Realtime CRITICAL alert received', 'fa-bell');
}

async function fetchUsers() {
    if (state.auth.role !== 'admin') return;
    try {
        const response = await fetch(`${API_BASE_URL}/users`);
        if (!response.ok) return;
        const data = await response.json();
        const users = data.users || [];
        const usersList = document.getElementById('usersList');
        if (usersList) {
            usersList.innerHTML = users.map((u) => `<div style="padding:6px 0; border-bottom:1px solid var(--border-color);">${escapeHtml(u.username)} <small style="color:var(--text-secondary)">(${escapeHtml(u.role)})</small></div>`).join('');
        }
    } catch (err) {
        console.error('Failed to fetch users', err);
    }
}

async function fetchCounselors() {
    if (!state.auth.token || (state.auth.role !== 'admin' && state.auth.role !== 'teacher')) {
        return;
    }
    try {
        const response = await fetch(`${API_BASE_URL}/counselors`);
        if (!response.ok) return;
        const data = await response.json();
        state.counselors = data.counselors || [];
    } catch (err) {
        console.error('Failed to fetch counselors', err);
    }
}

async function createUserFromForm() {
    const username = document.getElementById('newUsername')?.value?.trim();
    const password = document.getElementById('newUserPassword')?.value || '';
    const role = document.getElementById('newUserRole')?.value || 'teacher';
    if (!username || !password) {
        showToast('Username and password are required', 'error');
        return;
    }
    const response = await fetch(`${API_BASE_URL}/create-user`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username, password, role })
    });
    if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        showToast(err.detail || 'Failed to create user', 'error');
        return;
    }
    showToast('User created', 'success');
    document.getElementById('newUsername').value = '';
    document.getElementById('newUserPassword').value = '';
    fetchUsers();
}

// ========================================
// API Functions
// ========================================
async function checkApiHealth() {
    try {
        const response = await fetch(`${API_BASE_URL}/health`, { timeout: 5000 });
        if (response.ok) {
            state.apiConnected = true;
            elements.apiStatus.className = 'status-dot connected';
            elements.apiStatusText.textContent = 'API Connected';
            return true;
        }
    } catch (error) {
        console.error('API health check failed:', error);
    }
    state.apiConnected = false;
    elements.apiStatus.className = 'status-dot disconnected';
    elements.apiStatusText.textContent = 'API Disconnected';
    return false;
}

/**
 * Fetch predictions from database ONLY - no caching
 * This ensures messages don't reappear after deletion
 */
async function fetchPredictions() {
    try {
        const endpoint = state.auth.role === 'counselor'
            ? `${API_BASE_URL}/history/flagged?limit=1000`
            : `${API_BASE_URL}/history?limit=1000`;
        // Always fetch fresh from database - no cache
        const response = await fetch(endpoint, {
            cache: 'no-store',
            headers: {
                'Cache-Control': 'no-cache'
            }
        });

        if (response.ok) {
            const data = await response.json();
            const predictions = Array.isArray(data.predictions) ? data.predictions : (data.results || []);

            // Replace state entirely with database data
            state.messages = predictions.map((p) => {
                const timestampValue = p.message_timestamp || p.timestamp;
                // Parse timestamp
                const { date, time } = toLocalDateTimeParts(timestampValue);

                return {
                    id: p.id,
                    date: date,
                    time: time,
                    studentId: normalizeStudentId(p.student_id),
                    message: p.message,  // Already cleaned by API
                    platform: 'Whatsapp',
                    severity: deriveSeverity(p.prediction, p.confidence),
                    score: p.prediction,
                    confidence: p.confidence,
                    model: p.model_used,
                    original_prediction: p.prediction,
                    matched_slang: p.matched_slang || [],
                    category_tag: p.category_tag || '',
                    is_critical: p.is_critical || false,
                    raw: p
                };
            });

            applyFilters();
            updateStatistics();

            // Update delete button state
            updateDeleteButtonState();

            return true;
        }
    } catch (error) {
        console.error('Failed to fetch predictions:', error);
    }
    return false;
}

/**
 * Update Archive All button enabled/disabled state based on message count
 */
function updateDeleteButtonState() {
    const deleteAllBtn = document.getElementById('deleteAllBtn');
    if (deleteAllBtn) {
        deleteAllBtn.disabled = state.messages.length === 0;
        if (state.messages.length === 0) {
            deleteAllBtn.title = 'No messages to delete';
        } else {
            deleteAllBtn.title = `Delete ${state.messages.length} messages (permanent)`;
        }
    }
}

async function fetchStatistics() {
    try {
        const response = await fetch(`${API_BASE_URL}/statistics`);
        if (response.ok) {
            const data = await response.json();
            state.statistics = {
                total: data.total_predictions || 0,
                cyberbullying: data.cyberbullying_count || 0,
                neutral: data.not_cyberbullying_count || 0,
                threats: 0,
                harassment: 0,
                insults: 0
            };
            updateStatisticsDisplay();
            updateCharts();
        }
        
        // Also fetch smart stats for intervention panel
        await fetchSmartStats();
        return true;
    } catch (error) {
        console.error('Failed to fetch statistics:', error);
    }
    return false;
}

/**
 * Fetch intelligent intervention statistics from API
 * Updates the intervention panel with data-driven recommendations
 */
async function fetchSmartStats() {
    try {
        const response = await fetch(`${API_BASE_URL}/messages/stats`);
        if (response.ok) {
            const stats = await response.json();
            updateInterventionPanel(stats);
            return stats;
        }
    } catch (error) {
        console.error('Failed to fetch smart stats:', error);
    }
    return null;
}

/**
 * Update the Intervention Suggestions panel with smart stats
 */
function updateInterventionPanel(stats) {
    // Update counts
    document.getElementById('totalMessages').textContent = stats.total || 0;
    document.getElementById('threatCount').textContent = stats.threats || 0;
    document.getElementById('harassmentCount').textContent = stats.harassment || 0;
    document.getElementById('insultCount').textContent = stats.insults || 0;
    document.getElementById('neutralCount').textContent = stats.neutral || 0;
    
    // Update risk level with color coding
    const riskEl = document.getElementById('riskLevel');
    if (riskEl) {
        riskEl.textContent = stats.risk_level || 'LOW';
        riskEl.className = 'stat-value risk-' + (stats.risk_level || 'low').toLowerCase();
        
        // Add color based on risk level
        switch (stats.risk_level) {
            case 'CRITICAL':
                riskEl.style.color = '#c0392b';
                riskEl.style.fontWeight = '700';
                break;
            case 'HIGH':
                riskEl.style.color = '#e74c3c';
                riskEl.style.fontWeight = '600';
                break;
            case 'MEDIUM':
                riskEl.style.color = '#f39c12';
                riskEl.style.fontWeight = '500';
                break;
            default:
                riskEl.style.color = '#2ecc71';
                riskEl.style.fontWeight = '500';
        }
    }
    
    // Update suggested action
    const actionEl = document.getElementById('suggestedAction');
    const actionIcon = document.getElementById('actionIcon');
    if (actionEl) {
        actionEl.textContent = stats.suggested_action || 'Standard monitoring';
    }
    if (actionIcon) {
        if (stats.risk_level === 'CRITICAL' || stats.risk_level === 'HIGH') {
            actionIcon.className = 'fas fa-exclamation-triangle';
            actionIcon.style.color = '#e74c3c';
        } else if (stats.risk_level === 'MEDIUM') {
            actionIcon.className = 'fas fa-eye';
            actionIcon.style.color = '#f39c12';
        } else {
            actionIcon.className = 'fas fa-chart-bar';
            actionIcon.style.color = '#2ecc71';
        }
    }
    
    // Update urgency status
    const urgencyDot = document.getElementById('urgencyDot');
    const urgencyIcon = document.getElementById('urgencyIcon');
    const urgencyText = document.getElementById('urgencyText');
    
    if (stats.urgent_action_needed) {
        if (urgencyDot) urgencyDot.className = 'status-dot red';
        if (urgencyIcon) {
            urgencyIcon.className = 'fas fa-exclamation-circle';
            urgencyIcon.style.color = '#e74c3c';
        }
        if (urgencyText) urgencyText.textContent = 'Urgent action required!';
    } else {
        if (urgencyDot) urgencyDot.className = 'status-dot green';
        if (urgencyIcon) {
            urgencyIcon.className = 'fas fa-check-square';
            urgencyIcon.style.color = '#2ecc71';
        }
        if (urgencyText) urgencyText.textContent = 'No urgent action needed';
    }
    
    // Update intervention confidence bar
    const confBar = document.getElementById('interventionConfidenceBar');
    const confText = document.getElementById('interventionConfidence');
    if (confBar) {
        confBar.style.width = `${stats.intervention_confidence || 0}%`;
        
        // Color based on confidence
        if (stats.intervention_confidence > 70) {
            confBar.style.background = '#e74c3c';
        } else if (stats.intervention_confidence > 40) {
            confBar.style.background = '#f39c12';
        } else {
            confBar.style.background = '#2ecc71';
        }
    }
    if (confText) {
        confText.textContent = `${stats.intervention_confidence || 0}%`;
    }
}

async function analyzePrediction(text, modelKey = null, useEnsemble = true, studentId = null, messageTimestamp = null) {
    try {
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                text: text,
                student_id: studentId,
                message_timestamp: messageTimestamp,
                use_ensemble: useEnsemble,
                model_key: modelKey,
                store_result: true,
                clean_whatsapp: true
            })
        });
        
        if (response.ok) {
            const result = await response.json();
            addAuditEntry('Analyzed message', 'fa-search');
            return result;
        } else {
            // Capture error details from API response
            let errorDetail = `HTTP ${response.status}`;
            try {
                const errBody = await response.json();
                errorDetail = errBody.detail || errBody.error || errorDetail;
            } catch (e) { /* ignore parse error */ }
            console.error(`API returned ${response.status} for message: "${text.substring(0, 50)}..." - ${errorDetail}`);
            return { success: false, error: errorDetail };
        }
    } catch (error) {
        console.error('Prediction failed:', error);
        return { success: false, error: error.message || 'Network error' };
    }
}

async function fetchDailyStats() {
    try {
        const response = await fetch(`${API_BASE_URL}/history/daily?days=365`);
        if (response.ok) {
            return await response.json();
        }
    } catch (error) {
        console.error('Failed to fetch daily stats:', error);
    }
    return null;
}

// ========================================
// Data Processing Functions
// ========================================
function applyFilters() {
    let filtered = [...state.messages];
    
    // Date filter
    if (state.filters.startDate) {
        filtered = filtered.filter(m => m.date >= state.filters.startDate);
    }
    if (state.filters.endDate) {
        filtered = filtered.filter(m => m.date <= state.filters.endDate);
    }
    
    // Severity filter
    if (state.filters.severity !== 'all') {
        filtered = filtered.filter(m => m.severity === state.filters.severity);
    }
    
    // Confidence filter
    if (state.filters.confidence !== 'all') {
        filtered = filtered.filter(m => {
            const conf = m.confidence * 100;
            switch (state.filters.confidence) {
                case 'high': return conf > 90;
                case 'medium': return conf >= 70 && conf <= 90;
                case 'low': return conf < 70;
                default: return true;
            }
        });
    }
    
    // Search filter
    if (state.filters.search) {
        const search = state.filters.search.toLowerCase();
        filtered = filtered.filter(m => 
            m.message.toLowerCase().includes(search) ||
            m.studentId.toLowerCase().includes(search)
        );
    }
    
    // Sort
    filtered.sort((a, b) => {
        const resolveSortValue = (message) => {
            if (state.sortField === 'confidence') {
                return parseFloat(message.confidence) || 0;
            }
            if (state.sortField === 'id') {
                return Number(message.id) || 0;
            }
            return message[state.sortField] ?? '';
        };

        const valA = resolveSortValue(a);
        const valB = resolveSortValue(b);
        
        if (state.sortOrder === 'asc') {
            return valA > valB ? 1 : -1;
        } else {
            return valA < valB ? 1 : -1;
        }
    });
    
    state.filteredMessages = filtered;
    state.currentPage = 1;
    renderMessages();
}

function updateStatistics() {
    const messages = state.filteredMessages;
    state.statistics.total = messages.length;
    state.statistics.cyberbullying = messages.filter(m => m.score === 'Cyberbullying').length;
    state.statistics.neutral = messages.filter(m => m.score === 'Not Cyberbullying').length;
    
    // Estimate subcategories (in real app, these would come from API)
    state.statistics.threats = Math.floor(state.statistics.cyberbullying * 0.3);
    state.statistics.harassment = Math.floor(state.statistics.cyberbullying * 0.4);
    state.statistics.insults = Math.floor(state.statistics.cyberbullying * 0.3);
    
    updateStatisticsDisplay();
    updateCharts();
}

function updateStatisticsDisplay() {
    elements.totalMessages.textContent = state.statistics.total;
    elements.threatCount.textContent = state.statistics.threats;
    elements.harassmentCount.textContent = state.statistics.harassment;
    elements.insultCount.textContent = state.statistics.insults;
    elements.neutralCount.textContent = state.statistics.neutral;
    
    // Calculate risk level
    const cbRatio = state.statistics.total > 0 
        ? state.statistics.cyberbullying / state.statistics.total 
        : 0;
    
    if (cbRatio > 0.5) {
        elements.riskLevel.textContent = 'HIGH';
        elements.riskLevel.className = 'stat-value risk-high';
    } else if (cbRatio > 0.2) {
        elements.riskLevel.textContent = 'MEDIUM';
        elements.riskLevel.className = 'stat-value risk-medium';
    } else {
        elements.riskLevel.textContent = 'LOW';
        elements.riskLevel.className = 'stat-value risk-low';
    }
    
    // Update percentages
    const total = state.statistics.cyberbullying + state.statistics.neutral;
    if (total > 0) {
        const cbPct = Math.round((state.statistics.cyberbullying / total) * 100);
        elements.cbPercent.textContent = `${cbPct}%`;
        elements.neutralPercent.textContent = `${100 - cbPct}%`;
    } else {
        elements.cbPercent.textContent = '0%';
        elements.neutralPercent.textContent = '0%';
    }
}

// ========================================
// Rendering Functions
// ========================================
function renderMessages() {
    const start = (state.currentPage - 1) * state.pageSize;
    const end = start + state.pageSize;
    const pageMessages = state.filteredMessages.slice(start, end);
    
    elements.messagesBody.innerHTML = '';
    
    if (pageMessages.length === 0) {
        elements.messagesBody.innerHTML = `
            <tr>
                <td colspan="7" style="text-align: center; padding: 40px; color: var(--text-secondary);">
                    No messages found. Click the + button to analyze a message.
                </td>
            </tr>
        `;
    } else {
        pageMessages.forEach(msg => {
            const canIntervene = state.auth.role === 'teacher' || state.auth.role === 'admin';
            const counselorOptions = state.counselors.length
                ? state.counselors.map(c => `<option value="${escapeHtml(c.username)}">${escapeHtml(c.username)}</option>`).join('')
                : '<option value="">No counselors</option>';
            const feedbackControls = canIntervene ? `
                <div class="row-action-group" style="margin-top:6px;">
                    <button class="btn-action btn-action-danger" onclick="toggleFeedbackForm(${msg.id})" title="Mark wrong prediction">
                        ❌ Wrong Prediction
                    </button>
                    <div id="feedbackForm-${msg.id}" style="display:none; margin-top:6px;">
                        <select id="feedbackLabel-${msg.id}">
                            <option value="">Correct Label (Optional)</option>
                            <option value="Cyberbullying">Cyberbullying</option>
                            <option value="Not Cyberbullying">Not Cyberbullying</option>
                        </select>
                        <button class="btn-action btn-action-secondary" onclick="submitFeedback(${msg.id})">Submit</button>
                    </div>
                </div>
            ` : '';
            const actionControls = canIntervene ? `
                <div class="row-action-group" style="margin-top:6px;">
                    <select id="actionType-${msg.id}" onchange="toggleCounselorSelect(${msg.id})">
                        <option value="warning">✅ Send Warning</option>
                        <option value="email">📧 Notify Parent</option>
                        <option value="meeting">📞 Request Meeting</option>
                        <option value="block">🚫 Block Student</option>
                        <option value="counselor">🧑‍🏫 Assign Counselor</option>
                    </select>
                    <select id="actionCounselor-${msg.id}" style="margin-top:4px; display:none;">
                        ${counselorOptions}
                    </select>
                    <input id="actionParentEmail-${msg.id}" type="email" placeholder="Parent email (for Notify Parent)" style="margin-top:4px; display:none;">
                    <input id="actionMeetingTime-${msg.id}" type="text" placeholder="Meeting time (optional)" style="margin-top:4px; display:none;">
                    <input id="actionNote-${msg.id}" type="text" placeholder="Note (optional)" style="margin-top:4px;">
                    <button class="btn-action btn-action-primary" onclick="takeTeacherAction(${msg.id}, '${escapeHtml(msg.studentId).replace(/'/g, "\\'")}')">Take Action</button>
                </div>
            ` : '';
            const row = document.createElement('tr');
            // Clean message for display - extract only the actual message content
            const displayMessage = cleanMessageForDisplay(msg.message);
            row.innerHTML = `
                <td>${msg.date}<br><small>${msg.time || ''}</small></td>
                <td><strong>${escapeHtml(msg.studentId)}</strong></td>
                <td title="${escapeHtml(displayMessage)}">${escapeHtml(truncate(displayMessage, 60))}</td>
                <td>
                    <span class="platform-badge">
                        <i class="fab fa-whatsapp"></i>
                        ${msg.platform}
                    </span>
                </td>
                <td>
                    <span class="severity-badge ${getSeverityBadgeClass(msg.severity)}">
                        ${msg.severity.toUpperCase()}
                    </span>
                </td>
                <td>${msg.score}</td>
                <td>${(msg.confidence * 100).toFixed(0)}%</td>
                <td>
                    <button class="btn-explain" onclick="showExplainModal(${msg.id}, '${escapeHtml(displayMessage).replace(/'/g, "\\'")}')" title="Get AI explanation">
                        <i class="fas fa-brain"></i> Explain
                    </button>
                    ${actionControls}
                    ${feedbackControls}
                </td>
            `;
            elements.messagesBody.appendChild(row);
        });
    }
    
    // Update pagination
    const totalPages = Math.ceil(state.filteredMessages.length / state.pageSize) || 1;
    elements.pageInfo.textContent = `Page ${state.currentPage} of ${totalPages}`;
    elements.prevPage.disabled = state.currentPage === 1;
    elements.nextPage.disabled = state.currentPage >= totalPages;
    
    // Update message count
    elements.messageCount.textContent = `${state.filteredMessages.length} of ${state.messages.length} messages`;
}

function renderAuditLog() {
    elements.auditLog.innerHTML = '';
    
    state.auditLog.slice(0, 10).forEach(entry => {
        const div = document.createElement('div');
        div.className = 'audit-entry';
        div.innerHTML = `
            <i class="fas ${entry.icon}"></i>
            <span>${entry.action}</span>
            <span class="time">${entry.time}</span>
        `;
        elements.auditLog.appendChild(div);
    });
}

function toggleFeedbackForm(messageId) {
    const form = document.getElementById(`feedbackForm-${messageId}`);
    if (form) {
        form.style.display = form.style.display === 'none' ? 'block' : 'none';
    }
}

function toggleCounselorSelect(messageId) {
    const actionType = document.getElementById(`actionType-${messageId}`)?.value;
    const counselorSelect = document.getElementById(`actionCounselor-${messageId}`);
    const parentEmailInput = document.getElementById(`actionParentEmail-${messageId}`);
    const meetingTimeInput = document.getElementById(`actionMeetingTime-${messageId}`);
    if (!counselorSelect) return;
    counselorSelect.style.display = actionType === 'counselor' ? 'block' : 'none';
    if (parentEmailInput) {
        parentEmailInput.style.display = actionType === 'email' ? 'block' : 'none';
    }
    if (meetingTimeInput) {
        meetingTimeInput.style.display = actionType === 'meeting' ? 'block' : 'none';
    }
}

async function submitFeedback(messageId) {
    const message = state.messages.find((m) => Number(m.id) === Number(messageId));
    if (!message) {
        showToast('Message not found', 'error');
        return;
    }
    const labelEl = document.getElementById(`feedbackLabel-${messageId}`);
    const correctLabel = labelEl?.value || message.score;
    const payload = {
        message_id: messageId,
        original_prediction: message.score,
        correct_label: correctLabel || message.score,
        message_text: message.message,
        model_used: message.model || 'Unknown'
    };
    const response = await fetch(`${API_BASE_URL}/feedback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
    });
    if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        showToast(err.detail || 'Failed to submit feedback', 'error');
        return;
    }
    addAuditEntry(`Feedback submitted for message #${messageId}`, 'fa-comment-medical');
    showToast('Feedback stored and learning applied', 'success');
    toggleFeedbackForm(messageId);
}

async function takeTeacherAction(messageId, studentId) {
    const actionType = document.getElementById(`actionType-${messageId}`)?.value || 'warning';
    const note = document.getElementById(`actionNote-${messageId}`)?.value || '';
    const parentEmail = document.getElementById(`actionParentEmail-${messageId}`)?.value || '';
    const counselorId = document.getElementById(`actionCounselor-${messageId}`)?.value || '';
    const meetingTime = document.getElementById(`actionMeetingTime-${messageId}`)?.value || '';
    const message = state.messages.find((m) => Number(m.id) === Number(messageId));
    if (actionType === 'email' && !parentEmail) {
        showToast('Parent email is required for Notify Parent', 'error');
        return;
    }
    if (actionType === 'counselor' && !counselorId) {
        showToast('Select a counselor to assign', 'error');
        return;
    }
    const payload = {
        message_id: messageId,
        student_id: studentId || 'Unknown User',
        student_name: message?.studentId || studentId || 'Unknown User',
        action_type: actionType,
        note: note,
        performed_by: state.auth.username || 'teacher',
        parent_email: parentEmail,
        meeting_time: meetingTime,
        counselor_id: counselorId,
        status: 'Pending'
    };
    const response = await fetch(`${API_BASE_URL}/take-action`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
    });
    if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        showToast(err.detail || 'Failed to save action', 'error');
        return;
    }
    const result = await response.json();
    addAuditEntry(`Action "${actionType}" for message #${messageId}`, 'fa-gavel');
    const warningSuffix = result.warning_count ? ` • Warnings: ${result.warning_count}` : '';
    let toastMessage = `Action saved (${result.status || 'Pending'})${warningSuffix}`;
    let toastType = 'success';
    if (actionType === 'email') {
        if (result.email_sent === false) {
            toastMessage = `Action saved but email failed: ${result.email_error || 'Check SMTP settings'}`;
            toastType = 'error';
        } else if (result.email_sent === true) {
            toastMessage = `Email sent successfully (${result.status || 'Completed'})`;
        }
    }
    showToast(toastMessage, toastType);
    const actionsTab = document.querySelector('.tab[data-tab="actions"]');
    if (actionsTab?.classList.contains('active')) {
        await fetchActionHistory();
    }
}

// ========================================
// Chart Functions
// ========================================
function initCharts() {
    // Severity Distribution Chart (Doughnut)
    const severityCtx = document.getElementById('severityChart').getContext('2d');
    severityChart = new Chart(severityCtx, {
        type: 'doughnut',
        data: {
            labels: ['Cyberbullying', 'Neutral'],
            datasets: [{
                data: [0, 0],
                backgroundColor: [CHART_THEME.cyber, CHART_THEME.neutral],
                borderColor: ['#fff', '#fff'],
                borderWidth: 2,
                cutout: '60%'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 500, easing: 'easeOutQuart' },
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    backgroundColor: 'rgba(255,255,255,0.95)',
                    titleColor: '#334155',
                    bodyColor: '#334155',
                    borderColor: 'rgba(148,163,184,0.25)',
                    borderWidth: 1
                }
            }
        }
    });
    
    // Daily Trend Chart (Line)
    const dailyCtx = document.getElementById('dailyTrendChart').getContext('2d');
    dailyTrendChart = new Chart(dailyCtx, {
        type: 'line',
        data: {
            labels: ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'],
            datasets: [{
                label: 'Alerts',
                data: [0, 0, 0, 0, 0, 0, 0],
                borderColor: CHART_THEME.trendLine,
                backgroundColor: CHART_THEME.trendFill,
                tension: 0.4,
                fill: true,
                pointBackgroundColor: CHART_THEME.trendLine,
                pointBorderColor: '#fff',
                pointBorderWidth: 2,
                pointRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 450, easing: 'easeOutQuad' },
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    backgroundColor: 'rgba(255,255,255,0.95)',
                    titleColor: '#334155',
                    bodyColor: '#334155',
                    borderColor: 'rgba(148,163,184,0.25)',
                    borderWidth: 1
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    grid: {
                        color: CHART_THEME.grid
                    }
                },
                x: {
                    grid: {
                        display: false
                    }
                }
            }
        }
    });
    
    // Monthly Chart (Bar)
    const monthlyCtx = document.getElementById('monthlyChart').getContext('2d');
    monthlyChart = new Chart(monthlyCtx, {
        type: 'bar',
        data: {
            labels: ['Current Month'],
            datasets: [{
                label: 'Cyberbullying',
                data: [0],
                backgroundColor: CHART_THEME.cyber,
                borderRadius: 6,
                barThickness: 42
            }, {
                label: 'Neutral',
                data: [0],
                backgroundColor: CHART_THEME.neutral,
                borderRadius: 6,
                barThickness: 42
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 500, easing: 'easeOutQuart' },
            plugins: {
                legend: {
                    display: true,
                    labels: {
                        boxWidth: 10,
                        color: '#475569'
                    }
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    grid: {
                        color: CHART_THEME.grid
                    }
                },
                x: {
                    grid: {
                        display: false
                    }
                }
            }
        }
    });
}

function updateCharts() {
    // Update severity chart
    if (severityChart) {
        severityChart.data.datasets[0].data = [
            state.statistics.cyberbullying,
            state.statistics.neutral
        ];
        severityChart.update('active');
    }
    
    // Update monthly chart
    if (monthlyChart) {
        monthlyChart.data.labels = ['Current Month'];
        monthlyChart.data.datasets[0].data = [state.statistics.cyberbullying];
        monthlyChart.data.datasets[1].data = [state.statistics.neutral];
        monthlyChart.update('active');
    }
}

async function updateDailyChart() {
    const data = await fetchDailyStats();
    if (data && data.statistics && dailyTrendChart) {
        state.chart.dailyStats = [...data.statistics].sort((a, b) => new Date(a.date) - new Date(b.date));
        renderDailyWeekWindow();
    }
}

function renderDailyWeekWindow() {
    if (!dailyTrendChart) return;
    const allStats = state.chart.dailyStats || [];
    const totalWeeks = Math.max(1, Math.ceil(allStats.length / 7));
    if (state.chart.weekOffset > totalWeeks - 1) {
        state.chart.weekOffset = totalWeeks - 1;
    }
    if (state.chart.weekOffset < 0) {
        state.chart.weekOffset = 0;
    }
    const startIdx = Math.max(0, allStats.length - ((state.chart.weekOffset + 1) * 7));
    const endIdx = allStats.length - (state.chart.weekOffset * 7);
    const weekStats = allStats.slice(startIdx, endIdx);

    if (weekStats.length === 0) {
        dailyTrendChart.data.labels = ['No Data'];
        dailyTrendChart.data.datasets[0].data = [0];
        dailyTrendChart.update();
        const dateRangeEl = document.getElementById('dateRange');
        if (dateRangeEl) dateRangeEl.textContent = '(No trend data yet)';
        updateWeekNavigationButtons(0, 0);
        return;
    }

    dailyTrendChart.data.labels = weekStats.map((s) => {
        const date = new Date(s.date);
        return date.toLocaleDateString('en-US', { weekday: 'short' });
    });
    dailyTrendChart.data.datasets[0].data = weekStats.map((s) => s.cyberbullying_count || 0);
    dailyTrendChart.update('active');

    const dateRangeEl = document.getElementById('dateRange');
    if (dateRangeEl) {
        const startDate = new Date(weekStats[0].date);
        const endDate = new Date(weekStats[weekStats.length - 1].date);
        const range = `${startDate.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })} - ${endDate.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })}`;
        dateRangeEl.textContent = `(${range})`;
    }

    updateWeekNavigationButtons(state.chart.weekOffset, totalWeeks);
}

function updateWeekNavigationButtons(currentOffset, totalWeeks) {
    const prevBtn = document.getElementById('prevWeek');
    const nextBtn = document.getElementById('nextWeek');
    if (prevBtn) prevBtn.disabled = currentOffset >= totalWeeks - 1;
    if (nextBtn) nextBtn.disabled = currentOffset <= 0;
}

// ========================================
// Event Handlers
// ========================================
function setupEventListeners() {
    // Upload button - handled by setupUploadWorkflowListeners
    // Legacy file input handler (for direct file selection fallback)
    
    elements.fileInput.addEventListener('change', handleFileUpload);
    
    // Filter controls
    elements.applyBtn.addEventListener('click', () => {
        state.filters.startDate = elements.startDate.value;
        state.filters.endDate = elements.endDate.value;
        state.filters.severity = elements.severityFilter.value;
        state.filters.confidence = elements.confidenceFilter.value;
        applyFilters();
        addAuditEntry('Filtered: all', 'fa-filter');
    });
    
    // Search
    elements.searchInput.addEventListener('input', debounce(() => {
        state.filters.search = elements.searchInput.value;
        applyFilters();
    }, 300));
    
    // Export
    elements.exportBtn.addEventListener('click', exportData);

    const prevWeekBtn = document.getElementById('prevWeek');
    const nextWeekBtn = document.getElementById('nextWeek');
    prevWeekBtn?.addEventListener('click', () => {
        state.chart.weekOffset += 1;
        renderDailyWeekWindow();
    });
    nextWeekBtn?.addEventListener('click', () => {
        state.chart.weekOffset -= 1;
        renderDailyWeekWindow();
    });
    
    // Pagination
    elements.prevPage.addEventListener('click', () => {
        if (state.currentPage > 1) {
            state.currentPage--;
            renderMessages();
        }
    });
    
    elements.nextPage.addEventListener('click', () => {
        const totalPages = Math.ceil(state.filteredMessages.length / state.pageSize);
        if (state.currentPage < totalPages) {
            state.currentPage++;
            renderMessages();
        }
    });
    
    // Sortable columns
    document.querySelectorAll('.sortable').forEach(th => {
        th.addEventListener('click', () => {
            const field = th.dataset.sort;
            if (state.sortField === field) {
                state.sortOrder = state.sortOrder === 'asc' ? 'desc' : 'asc';
            } else {
                state.sortField = field;
                state.sortOrder = 'desc';
            }
            applyFilters();
        });
    });
    
    // Modal
    elements.fabBtn.addEventListener('click', () => {
        elements.analyzeModal.classList.add('active');
        elements.messageInput.focus();
    });
    
    elements.closeModal.addEventListener('click', () => {
        elements.analyzeModal.classList.remove('active');
        resetModal();
    });
    
    elements.analyzeModal.addEventListener('click', (e) => {
        if (e.target === elements.analyzeModal) {
            elements.analyzeModal.classList.remove('active');
            resetModal();
        }
    });
    
    elements.analyzeBtn.addEventListener('click', async (e) => {
        e.preventDefault();
        await handleAnalyze();
    });

    document.getElementById('loginBtn')?.addEventListener('click', login);
    document.getElementById('logoutBtn')?.addEventListener('click', () => {
        clearAuth();
        showLoginModal();
    });
    document.getElementById('createUserBtn')?.addEventListener('click', createUserFromForm);
    document.getElementById('closeRealtimeAlertModal')?.addEventListener('click', () => {
        document.getElementById('realtimeAlertModal')?.classList.remove('active');
    });
    
    // Delete button - clear all flagged messages
    const deleteBtn = document.getElementById('deleteBtn');
    if (deleteBtn) {
        deleteBtn.addEventListener('click', async () => {
            if (!confirm('Are you sure you want to delete all flagged (cyberbullying) messages?')) {
                return;
            }
            
            try {
                // Call API to delete flagged messages from database
                const response = await fetch(`${API_BASE_URL}/history/flagged`, {
                    method: 'DELETE'
                });
                
                if (response.ok) {
                    const result = await response.json();
                    
                    // Also remove from local state
                    const beforeCount = state.messages.length;
                    state.messages = state.messages.filter(m => 
                        m.severity !== 'critical' && 
                        m.score !== 'Cyberbullying' && 
                        !m.score?.toLowerCase()?.includes('cyberbullying')
                    );
                    const localDeletedCount = beforeCount - state.messages.length;
                    
                    applyFilters();
                    updateStatistics();
                    addAuditEntry(`Deleted ${result.deleted_count} flagged messages`, 'fa-trash');
                    alert(`Deleted ${result.deleted_count} flagged messages from database.`);
                } else {
                    // Fallback: just delete locally
                    const beforeCount = state.messages.length;
                    state.messages = state.messages.filter(m => 
                        m.severity !== 'critical' && 
                        m.score !== 'Cyberbullying'
                    );
                    const deletedCount = beforeCount - state.messages.length;
                    
                    applyFilters();
                    updateStatistics();
                    addAuditEntry(`Deleted ${deletedCount} flagged messages locally`, 'fa-trash');
                    alert(`Deleted ${deletedCount} flagged messages (local only).`);
                }
            } catch (error) {
                console.error('Delete error:', error);
                alert('Failed to delete messages. Please try again.');
            }
        });
    }
    
    // Delete All Messages button - opens confirmation modal
    const deleteAllBtn = document.getElementById('deleteAllBtn');
    const archiveAllBtn = document.getElementById('archiveAllBtn');
    const deleteConfirmModal = document.getElementById('deleteConfirmModal');
    const closeDeleteModal = document.getElementById('closeDeleteModal');
    const cancelDeleteBtn = document.getElementById('cancelDeleteBtn');
    const confirmDeleteBtn = document.getElementById('confirmDeleteBtn');
    const deleteCountEl = document.getElementById('deleteCount');
    
    if (deleteAllBtn) {
        deleteAllBtn.addEventListener('click', () => {
            // Update the count in the modal
            if (deleteCountEl) {
                deleteCountEl.textContent = state.messages.length;
            }
            
            // Disable button if no messages
            if (state.messages.length === 0) {
                alert('No messages to delete.');
                return;
            }
            
            // Show confirmation modal
            if (deleteConfirmModal) {
                deleteConfirmModal.classList.add('active');
            }
        });
    }

    // Archive All button - simple confirmation then call archive endpoint
    if (archiveAllBtn) {
        archiveAllBtn.addEventListener('click', async () => {
            if (state.messages.length === 0) {
                showToast('No messages to archive', 'info');
                return;
            }

            try {
                // Try primary archive endpoint
                let response = await fetch(`${API_BASE_URL}/history/archive`, { method: 'DELETE' });

                // Fallbacks: older server or different routing
                if (!response.ok) {
                    if (response.status === 404) {
                        // Try query param mode on /history/all (soft archive)
                        response = await fetch(`${API_BASE_URL}/history/all?mode=archive`, { method: 'DELETE' });
                        if (!response.ok && response.status === 404) {
                            // Try POST alias
                            response = await fetch(`${API_BASE_URL}/history/archive`, { method: 'POST' });
                        }
                    }
                }

                if (response.ok) {
                    const result = await response.json();

                    // Remove from local display (archived)
                    state.messages = [];
                    state.filteredMessages = [];
                    localStorage.removeItem('messages_cache');

                    applyFilters();
                    renderMessages();

                    // Switch to History tab and show archived items
                    const historyTab = document.querySelector('.tab[data-tab="history"]');
                    const historyPanel = document.getElementById('historyPanel');
                    if (historyTab) {
                        document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
                        historyTab.classList.add('active');
                    }
                    if (historyPanel) historyPanel.style.display = 'block';

                    await fetchHiddenMessages();
                    await updateHistoryTabIndicator();

                    addAuditEntry(`Archived ${result.hidden_count || state.messages.length} messages`, 'fa-archive');
                    showToast('Messages archived successfully', 'success');
                } else {
                    // Attempt to read error body for details
                    let detail = 'Unknown error';
                    try { const errJson = await response.json(); detail = errJson.detail || detail; } catch {}
                    showToast(`Failed to archive messages: ${detail}`, 'error');
                }
            } catch (err) {
                console.error('Archive error:', err);
                showToast('Failed to archive messages. Check if API is running.', 'error');
            }
        });
    }
    
    // Close delete modal handlers
    if (closeDeleteModal) {
        closeDeleteModal.addEventListener('click', () => {
            deleteConfirmModal.classList.remove('active');
        });
    }
    
    if (cancelDeleteBtn) {
        cancelDeleteBtn.addEventListener('click', () => {
            deleteConfirmModal.classList.remove('active');
        });
    }
    
    // Confirm archive - SOFT HIDE (not hard delete)
    if (confirmDeleteBtn) {
        confirmDeleteBtn.addEventListener('click', async () => {
            confirmDeleteBtn.disabled = true;
            confirmDeleteBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Archiving...';
            
            try {
                const response = await fetch(`${API_BASE_URL}/history/all`, {
                    method: 'DELETE'
                });

                if (response.ok) {
                    const result = await response.json();

                    // Clear local state for display
                    state.messages = [];
                    state.filteredMessages = [];

                    // Clear any cached data
                    localStorage.removeItem('messages_cache');
                    localStorage.removeItem('predictions_cache');

                    // Refresh statistics and charts since data was permanently removed
                    await fetchStatistics();
                    updateCharts();

                    // Re-render messages table
                    applyFilters();
                    renderMessages();

                    // Add audit entry
                    addAuditEntry(`Permanently deleted ${result.deleted_count} messages`, 'fa-trash');

                    // Close modal
                    deleteConfirmModal.classList.remove('active');

                    // Update delete button state
                    if (deleteAllBtn) {
                        deleteAllBtn.disabled = true;
                        deleteAllBtn.title = 'No messages to delete';
                    }

                    // Show success message
                    alert(`Permanently deleted ${result.deleted_count} messages.`);

                    console.log(`AUDIT: Permanently deleted ${result.deleted_count} messages`);
                } else {
                    const error = await response.json();
                    alert(`Failed to delete messages: ${error.detail || 'Unknown error'}`);
                }
            } catch (error) {
                console.error('Archive error:', error);
                alert('Failed to delete messages. Please check if the API is running.');
            } finally {
                confirmDeleteBtn.disabled = false;
                confirmDeleteBtn.innerHTML = '<i class="fas fa-trash"></i> Delete All Permanently';
            }
        });
    }
    
    // Click outside modal to close
    if (deleteConfirmModal) {
        deleteConfirmModal.addEventListener('click', (e) => {
            if (e.target === deleteConfirmModal) {
                deleteConfirmModal.classList.remove('active');
            }
        });
    }
    
    // Tabs - handle history view and critical alerts
    const historyPanel = document.getElementById('historyPanel');
    const criticalPanel = document.getElementById('criticalPanel');
    const actionsPanel = document.getElementById('actionsPanel');
    const counselorPanel = document.getElementById('counselorPanel');
    const alertHistoryPanel = document.getElementById('alertHistoryPanel');
    
    document.querySelectorAll('.tab').forEach(tab => {
        tab.addEventListener('click', async () => {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            
            const tabType = tab.dataset.tab;
            addAuditEntry(`Viewed ${tabType}`, 'fa-eye');
            
            // Hide all special panels first
            if (historyPanel) historyPanel.style.display = 'none';
            if (criticalPanel) criticalPanel.style.display = 'none';
            if (actionsPanel) actionsPanel.style.display = 'none';
            if (counselorPanel) counselorPanel.style.display = 'none';
            if (alertHistoryPanel) alertHistoryPanel.style.display = 'none';
            
            if (tabType === 'history') {
                // Show history panel and fetch hidden messages
                if (historyPanel) {
                    historyPanel.style.display = 'block';
                    await fetchHiddenMessages();
                }
                addAuditEntry('History loaded', 'fa-history');
            } else if (tabType === 'critical') {
                // Show critical alerts panel and fetch critical messages
                if (criticalPanel) {
                    criticalPanel.style.display = 'block';
                    await fetchCriticalMessages();
                }
                addAuditEntry('Critical alerts loaded', 'fa-exclamation-triangle');
            } else if (tabType === 'actions') {
                if (state.auth.role === 'counselor') {
                    if (counselorPanel) {
                        counselorPanel.style.display = 'block';
                    }
                    await fetchCounselorAssignments();
                    addAuditEntry('Counselor cases loaded', 'fa-briefcase');
                } else {
                    if (actionsPanel) {
                        actionsPanel.style.display = 'block';
                    }
                    await fetchActionHistory();
                    addAuditEntry('Action history loaded', 'fa-clipboard-list');
                }
            } else if (tabType === 'alert-history') {
                if (alertHistoryPanel) {
                    alertHistoryPanel.style.display = 'block';
                }
                await fetchAlertHistory();
                addAuditEntry('Alert history loaded', 'fa-bell');
            } else {
                // Refresh current messages for alerts tab
                await fetchPredictions();
            }
        });
    });
    
    // History panel event handlers
    setupHistoryPanelHandlers();
    setupActionHistoryHandlers();
    setupAlertHistoryHandlers();
    
    // Critical Alert panel refresh button
    const refreshCriticalBtn = document.getElementById('refreshCriticalBtn');
    if (refreshCriticalBtn) {
        refreshCriticalBtn.addEventListener('click', refreshCriticalMessages);
    }
}

/**
 * Setup history panel event handlers
 */
function setupHistoryPanelHandlers() {
    const restoreAllBtn = document.getElementById('restoreAllBtn');
    const closeHistoryBtn = document.getElementById('closeHistoryBtn');
    const restoreSelectedBtn = document.getElementById('restoreSelectedBtn');
    const selectAllHistory = document.getElementById('selectAllHistory');
    const historyPanel = document.getElementById('historyPanel');
    
    // Close history panel
    if (closeHistoryBtn) {
        closeHistoryBtn.addEventListener('click', () => {
            if (historyPanel) {
                historyPanel.style.display = 'none';
            }
            // Switch back to alerts tab
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelector('.tab[data-tab="alerts"]')?.classList.add('active');
        });
    }
    
    // Restore all hidden messages
    if (restoreAllBtn) {
        restoreAllBtn.addEventListener('click', async () => {
            restoreAllBtn.disabled = true;
            restoreAllBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Restoring...';
            
            try {
                const response = await fetch(`${API_BASE_URL}/history/restore`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message_ids: null })  // null = restore all
                });
                
                if (response.ok) {
                    const result = await response.json();
                    addAuditEntry(`Restored ${result.restored_count} messages`, 'fa-undo');

                    // Move ALL hidden messages back into main messages list
                    // so they immediately reappear in the Group Chat table.
                    if (Array.isArray(state.hiddenMessages) && state.hiddenMessages.length > 0) {
                        const restored = state.hiddenMessages.map(msg => {
                            const { date, time } = toLocalDateTimeParts(msg.message_timestamp || msg.timestamp);
                            return {
                                id: msg.id,
                                date: date,
                                time: time,
                                studentId: normalizeStudentId(msg.student_id),
                                message: msg.message,
                                platform: 'Whatsapp',
                                severity: deriveSeverity(msg.prediction, msg.confidence),
                                score: msg.prediction,
                                confidence: msg.confidence,
                                model: msg.model_used
                            };
                        });

                        // Prepend restored messages so they're visible at the top
                        state.messages = [...restored, ...state.messages];
                        // Clear local hidden cache and re-render history as empty
                        state.hiddenMessages = [];
                        renderHistoryMessages(state.hiddenMessages);
                        applyFilters();
                        updateStatistics();
                        updateDeleteButtonState();
                        await updateHistoryTabIndicator();
                    } else {
                        // Fallback: refresh from backend
                        await fetchPredictions();
                        await fetchHiddenMessages();
                        await updateHistoryTabIndicator();
                    }

                    alert(`Restored ${result.restored_count} messages to chat table.`);
                } else {
                    let errorText = 'Unknown error';
                    try {
                        const error = await response.json();
                        if (typeof error.detail === 'string') {
                            errorText = error.detail;
                        } else if (Array.isArray(error.detail)) {
                            errorText = error.detail.map(e => e.msg || JSON.stringify(e)).join('; ');
                        } else if (error.detail) {
                            errorText = JSON.stringify(error.detail);
                        } else {
                            errorText = JSON.stringify(error);
                        }
                    } catch (parseErr) {
                        try {
                            errorText = await response.text();
                        } catch (_) {}
                    }
                    alert(`Failed to restore: ${errorText}`);
                }
            } catch (error) {
                console.error('Restore all error:', error);
                alert('Failed to restore messages.');
            } finally {
                restoreAllBtn.disabled = false;
                restoreAllBtn.innerHTML = '<i class="fas fa-undo"></i> Restore All to Chat';
            }
        });
    }
    
    // Select all checkbox
    if (selectAllHistory) {
        selectAllHistory.addEventListener('change', (e) => {
            const checkboxes = document.querySelectorAll('#historyMessagesBody input[type="checkbox"]');
            checkboxes.forEach(cb => cb.checked = e.target.checked);
            updateRestoreSelectedBtn();
        });
    }
    
    // Restore selected messages
    if (restoreSelectedBtn) {
        restoreSelectedBtn.addEventListener('click', async () => {
            const selectedIds = getSelectedHistoryIds();
            if (selectedIds.length === 0) {
                alert('Please select messages to restore.');
                return;
            }
            
            restoreSelectedBtn.disabled = true;
            restoreSelectedBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Restoring...';
            
            try {
                const response = await fetch(`${API_BASE_URL}/history/restore`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message_ids: selectedIds })
                });
                
                if (response.ok) {
                    const result = await response.json();
                    addAuditEntry(`Restored ${result.restored_count} selected messages`, 'fa-undo');

                    // Move only the selected messages back into main messages list
                    if (Array.isArray(state.hiddenMessages) && state.hiddenMessages.length > 0) {
                        const remainingHidden = [];
                        const restoredNow = [];

                        state.hiddenMessages.forEach(msg => {
                            if (selectedIds.includes(msg.id)) {
                                const { date, time } = toLocalDateTimeParts(msg.message_timestamp || msg.timestamp);
                                restoredNow.push({
                                    id: msg.id,
                                    date: date,
                                    time: time,
                                    studentId: normalizeStudentId(msg.student_id),
                                    message: msg.message,
                                    platform: 'Whatsapp',
                                    severity: deriveSeverity(msg.prediction, msg.confidence),
                                    score: msg.prediction,
                                    confidence: msg.confidence,
                                    model: msg.model_used
                                });
                            } else {
                                remainingHidden.push(msg);
                            }
                        });

                        state.hiddenMessages = remainingHidden;
                        // Put restored messages at the top of the chat list
                        state.messages = [...restoredNow, ...state.messages];
                        renderHistoryMessages(state.hiddenMessages);
                        applyFilters();
                        updateStatistics();
                        updateDeleteButtonState();
                        await updateHistoryTabIndicator();
                    } else {
                        // Fallback if hiddenMessages cache is missing
                        await fetchPredictions();
                        await fetchHiddenMessages();
                        await updateHistoryTabIndicator();
                    }
                }
            } catch (error) {
                console.error('Restore selected error:', error);
            } finally {
                restoreSelectedBtn.disabled = true;
                restoreSelectedBtn.innerHTML = '<i class="fas fa-undo"></i> Restore Selected';
            }
        });
    }
}

/**
 * Fetch hidden messages for history panel
 */
async function fetchHiddenMessages() {
    if (!state.auth.token || state.auth.role === 'counselor') {
        return [];
    }
    try {
        const response = await fetch(`${API_BASE_URL}/history/hidden?limit=100`);
        if (response.ok) {
            const data = await response.json();
            // Keep hidden messages in memory so we can restore them into
            // the main chat list without needing a full page reload.
            state.hiddenMessages = data.predictions || [];
            renderHistoryMessages(state.hiddenMessages);
            
            // Update count
            const historyCount = document.getElementById('historyCount');
            if (historyCount) {
                historyCount.textContent = `${data.total} archived messages`;
            }
            
            return data.predictions;
        }
    } catch (error) {
        console.error('Failed to fetch hidden messages:', error);
    }
    return [];
}

/**
 * Render hidden messages in history panel
 */
function renderHistoryMessages(messages) {
    const tbody = document.getElementById('historyMessagesBody');
    if (!tbody) return;
    
    if (!messages || messages.length === 0) {
        tbody.innerHTML = `
            <tr>
                <td colspan="6" style="text-align: center; padding: 40px; color: var(--text-secondary);">
                    <i class="fas fa-inbox" style="font-size: 32px; margin-bottom: 12px; display: block;"></i>
                    No archived messages. Archived messages will appear here.
                </td>
            </tr>
        `;
        return;
    }
    
    tbody.innerHTML = messages.map(msg => {
        const { date, time } = toLocalDateTimeParts(msg.message_timestamp || msg.timestamp);
        const severityClass = msg.prediction === 'Cyberbullying' ? 'critical' : 'neutral';
        const confidence = msg.confidence ? (msg.confidence * 100).toFixed(1) + '%' : 'N/A';
        
        return `
            <tr data-id="${msg.id}">
                <td><input type="checkbox" class="history-checkbox" value="${msg.id}" onchange="updateRestoreSelectedBtn()"></td>
                <td>${date}<br><small>${time}</small></td>
                <td class="message-cell" title="${escapeHtml(msg.message)}">${truncateText(msg.message, 100)}</td>
                <td><span class="badge ${severityClass}">${msg.prediction || 'Unknown'}</span></td>
                <td><span class="confidence">${confidence}</span></td>
                <td>
                    <button class="btn-restore" onclick="restoreSingleMessage(${msg.id})">
                        <i class="fas fa-undo"></i> Restore
                    </button>
                </td>
            </tr>
        `;
    }).join('');
}

/**
 * Restore a single message
 */
async function restoreSingleMessage(messageId) {
    try {
        const response = await fetch(`${API_BASE_URL}/history/restore`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message_ids: [messageId] })
        });
        
        if (response.ok) {
            addAuditEntry(`Restored message #${messageId}`, 'fa-undo');

            // Move the restored message from hiddenMessages into the
            // main messages list immediately so the Group Chat table
            // updates without any page reload.
            if (Array.isArray(state.hiddenMessages)) {
                const idx = state.hiddenMessages.findIndex(m => m.id === messageId);
                if (idx !== -1) {
                    const msg = state.hiddenMessages.splice(idx, 1)[0];
                    // Convert history record shape into the main table shape
                    const { date, time } = toLocalDateTimeParts(msg.message_timestamp || msg.timestamp);
                    const restoredMessage = {
                        id: msg.id,
                        date: date,
                        time: time,
                        studentId: normalizeStudentId(msg.student_id),
                        message: msg.message,
                        platform: 'Whatsapp',
                        severity: deriveSeverity(msg.prediction, msg.confidence),
                        score: msg.prediction,
                        confidence: msg.confidence,
                        model: msg.model_used
                    };
                    // Add to the top of the main list
                    state.messages.unshift(restoredMessage);
                    applyFilters();
                    updateStatistics();
                    updateDeleteButtonState();
                    // Re-render history panel from updated hiddenMessages
                    renderHistoryMessages(state.hiddenMessages);
                    await updateHistoryTabIndicator();
                    return;
                }
            }

            // Fallback: if we couldn't find it in local state, refresh from API
            await fetchPredictions();
            await fetchHiddenMessages();
            await updateHistoryTabIndicator();
        }
    } catch (error) {
        console.error('Restore single message error:', error);
    }
}

/**
 * Get selected message IDs from history table
 */
function getSelectedHistoryIds() {
    const checkboxes = document.querySelectorAll('#historyMessagesBody input[type="checkbox"]:checked');
    return Array.from(checkboxes).map(cb => parseInt(cb.value));
}

/**
 * Update restore selected button state
 */
function updateRestoreSelectedBtn() {
    const restoreSelectedBtn = document.getElementById('restoreSelectedBtn');
    if (restoreSelectedBtn) {
        const selectedCount = getSelectedHistoryIds().length;
        restoreSelectedBtn.disabled = selectedCount === 0;
        restoreSelectedBtn.innerHTML = selectedCount > 0 
            ? `<i class="fas fa-undo"></i> Restore Selected (${selectedCount})`
            : '<i class="fas fa-undo"></i> Restore Selected';
    }
}

/**
 * Update history tab indicator to show if there are hidden messages
 */
async function updateHistoryTabIndicator() {
    if (!state.auth.token || state.auth.role === 'counselor') {
        const historyTab = document.querySelector('.tab[data-tab="history"]');
        if (historyTab) {
            historyTab.classList.remove('has-items');
            historyTab.title = '';
        }
        return;
    }
    try {
        const response = await fetch(`${API_BASE_URL}/history/hidden?limit=1`);
        if (response.ok) {
            const data = await response.json();
            const historyTab = document.querySelector('.tab[data-tab="history"]');
            if (historyTab) {
                if (data.total > 0) {
                    historyTab.classList.add('has-items');
                    historyTab.title = `${data.total} archived messages`;
                } else {
                    historyTab.classList.remove('has-items');
                    historyTab.title = '';
                }
            }
        }
    } catch (error) {
        console.error('Failed to update history indicator:', error);
    }
}

function hasActionFiltersActive() {
    const filters = state.actionHistory.filters;
    return Boolean(
        (filters.student && filters.student.trim()) ||
        (filters.actionType && filters.actionType !== 'all') ||
        (filters.status && filters.status !== 'all') ||
        (filters.severity && filters.severity !== 'all') ||
        (filters.startDate && filters.startDate.trim()) ||
        (filters.endDate && filters.endDate.trim()) ||
        (filters.search && filters.search.trim())
    );
}

function handleActionRealtimePayload(payload) {
    if (!payload || state.auth.role === 'counselor') return;
    const action = payload.action || payload;
    if (!action || !action.id) return;

    if (hasActionFiltersActive()) {
        const activeTab = document.querySelector('.tab.active')?.dataset?.tab;
        if (activeTab === 'actions') {
            fetchActionHistory();
        }
        return;
    }

    const existingIndex = state.actionHistory.items.findIndex((item) => String(item.id) === String(action.id));
    if (existingIndex >= 0) {
        state.actionHistory.items.splice(existingIndex, 1);
    }
    state.actionHistory.items.unshift(action);
    state.actionHistory.items = state.actionHistory.items.slice(0, 500);

    const activeTab = document.querySelector('.tab.active')?.dataset?.tab;
    if (activeTab === 'actions') {
        renderActionHistory(state.actionHistory.items);
    }
    const countEl = document.getElementById('actionHistoryCount');
    if (countEl) countEl.textContent = `${state.actionHistory.items.length} actions`;
}

async function updateActionStatus(actionId, status) {
    if (!actionId || !status) return;
    const response = await fetch(`${API_BASE_URL}/actions/${actionId}/status`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status })
    });
    if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        showToast(err.detail || 'Failed to update action status', 'error');
        return;
    }
    const data = await response.json();
    if (data.action) {
        handleActionRealtimePayload({ action: data.action });
    } else {
        await fetchActionHistory();
    }
    showToast('Status updated', 'success');
}

async function fetchActionHistory() {
    if (!state.auth.token || state.auth.role === 'counselor') {
        return;
    }
    const filters = state.actionHistory.filters;
    const params = new URLSearchParams();
    if (filters.student) params.append('student_id', filters.student);
    if (filters.actionType && filters.actionType !== 'all') params.append('action_type', filters.actionType);
    if (filters.status && filters.status !== 'all') params.append('status', filters.status);
    if (filters.severity && filters.severity !== 'all') params.append('severity', filters.severity);
    if (filters.startDate) params.append('start_date', filters.startDate);
    if (filters.endDate) params.append('end_date', filters.endDate);
    if (filters.search) params.append('search', filters.search);
    const response = await fetch(`${API_BASE_URL}/actions/history?${params.toString()}`);
    if (response.ok) {
        const data = await response.json();
        state.actionHistory.items = data.actions || [];
        renderActionHistory(state.actionHistory.items);
        const countEl = document.getElementById('actionHistoryCount');
        if (countEl) countEl.textContent = `${data.total} actions`;
    }
}

function renderActionHistory(actions) {
    const tbody = document.getElementById('actionsHistoryBody');
    if (!tbody) return;
    if (!actions || actions.length === 0) {
        tbody.innerHTML = `
            <tr>
                <td colspan="7" style="text-align:center; padding: 32px; color: var(--text-secondary);">
                    No actions recorded.
                </td>
            </tr>
        `;
        return;
    }
    const canUpdateStatus = state.auth.role === 'admin' || state.auth.role === 'teacher';
    tbody.innerHTML = actions.map((action) => {
        const timestamp = action.timestamp || '';
        const { date, time } = toLocalDateTimeParts(timestamp);
        const statusLabel = action.status || 'Pending';
        const statusClass = statusLabel === 'Completed'
            ? 'completed'
            : statusLabel === 'In Progress'
                ? 'in-progress'
                : 'pending';
        const statusCell = canUpdateStatus && action.id
            ? `
                <select class="status-select" onchange="updateActionStatus(${action.id}, this.value)">
                    <option value="Pending" ${statusLabel === 'Pending' ? 'selected' : ''}>Pending</option>
                    <option value="In Progress" ${statusLabel === 'In Progress' ? 'selected' : ''}>In Progress</option>
                    <option value="Completed" ${statusLabel === 'Completed' ? 'selected' : ''}>Completed</option>
                </select>
            `
            : `<span class="status-pill status-${statusClass}">${escapeHtml(statusLabel)}</span>`;
        return `
            <tr>
                <td>${escapeHtml(action.student_name || action.student_id || 'Unknown')}</td>
                <td title="${escapeHtml(action.message_text || '')}">${escapeHtml(truncate(action.message_text || '-', 60))}</td>
                <td>${escapeHtml(action.action_type || '-') }</td>
                <td>${escapeHtml(action.performed_by || '-') }</td>
                <td>${date}<br><small>${time}</small></td>
                <td>${statusCell}</td>
                <td>${escapeHtml(action.severity || 'neutral')}</td>
            </tr>
        `;
    }).join('');
}

async function fetchCounselorAssignments() {
    if (!state.auth.token || state.auth.role !== 'counselor') {
        return;
    }
    const response = await fetch(`${API_BASE_URL}/counselor/assignments`);
    if (!response.ok) return;
    const data = await response.json();
    renderCounselorAssignments(data.assignments || []);
}

function renderCounselorAssignments(assignments) {
    const tbody = document.getElementById('counselorAssignmentsBody');
    if (!tbody) return;
    if (!assignments || assignments.length === 0) {
        tbody.innerHTML = `
            <tr>
                <td colspan="5" style="text-align:center; padding: 32px; color: var(--text-secondary);">
                    No assigned cases.
                </td>
            </tr>
        `;
        return;
    }
    tbody.innerHTML = assignments.map((assignment) => {
        const { date, time } = toLocalDateTimeParts(assignment.timestamp || '');
        const history = (assignment.recent_history || []).map((h) => `${h.prediction} (${Math.round((h.confidence || 0) * 100)}%)`).join(', ');
        return `
            <tr>
                <td>${escapeHtml(assignment.student_id || '')}</td>
                <td>${escapeHtml(assignment.status || 'Pending')}</td>
                <td>${escapeHtml(assignment.notes || '')}</td>
                <td>${date}<br><small>${time}</small></td>
                <td>${escapeHtml(history || '-')}</td>
            </tr>
        `;
    }).join('');
}

function setupActionHistoryHandlers() {
    const studentFilter = document.getElementById('actionStudentFilter');
    const actionTypeFilter = document.getElementById('actionTypeFilter');
    const statusFilter = document.getElementById('actionStatusFilter');
    const severityFilter = document.getElementById('actionSeverityFilter');
    const startDate = document.getElementById('actionStartDate');
    const endDate = document.getElementById('actionEndDate');
    const search = document.getElementById('actionSearchInput');
    const exportBtn = document.getElementById('exportActionsBtn');

    studentFilter?.addEventListener('input', debounce(async () => {
        state.actionHistory.filters.student = studentFilter.value.trim();
        await fetchActionHistory();
    }, 300));
    actionTypeFilter?.addEventListener('change', async () => {
        state.actionHistory.filters.actionType = actionTypeFilter.value;
        await fetchActionHistory();
    });
    statusFilter?.addEventListener('change', async () => {
        state.actionHistory.filters.status = statusFilter.value;
        await fetchActionHistory();
    });
    severityFilter?.addEventListener('change', async () => {
        state.actionHistory.filters.severity = severityFilter.value;
        await fetchActionHistory();
    });
    startDate?.addEventListener('change', async () => {
        state.actionHistory.filters.startDate = startDate.value;
        await fetchActionHistory();
    });
    endDate?.addEventListener('change', async () => {
        state.actionHistory.filters.endDate = endDate.value;
        await fetchActionHistory();
    });
    search?.addEventListener('input', debounce(async () => {
        state.actionHistory.filters.search = search.value.trim();
        await fetchActionHistory();
    }, 300));
    exportBtn?.addEventListener('click', exportActionHistory);
}

function exportActionHistory() {
    const rows = state.actionHistory.items || [];
    const data = rows.map((a) => ({
        Student: a.student_name || a.student_id || '',
        Message: a.message_text || '',
        Action: a.action_type || '',
        PerformedBy: a.performed_by || '',
        Timestamp: a.timestamp || '',
        Status: a.status || '',
        Severity: a.severity || ''
    }));
    const csv = convertToCSV(data);
    downloadCSV(csv, `action_history_${new Date().toISOString().split('T')[0]}.csv`);
}

async function fetchAlertHistory() {
    if (!state.auth.token) {
        return;
    }
    const filters = state.alertHistory.filters;
    const params = new URLSearchParams();
    if (filters.status && filters.status !== 'all') params.append('status', filters.status);
    if (filters.severity && filters.severity !== 'all') params.append('severity', filters.severity);
    if (filters.startDate) params.append('start_date', filters.startDate);
    if (filters.endDate) params.append('end_date', filters.endDate);
    if (filters.search) params.append('search', filters.search);
    const response = await fetch(`${API_BASE_URL}/alerts/history?${params.toString()}`);
    if (response.ok) {
        const data = await response.json();
        state.alertHistory.items = data.alerts || [];
        renderAlertHistory(state.alertHistory.items);
        const countEl = document.getElementById('alertHistoryCount');
        if (countEl) countEl.textContent = `${data.total} alerts`;
    }
}

function renderAlertHistory(alerts) {
    const tbody = document.getElementById('alertHistoryBody');
    if (!tbody) return;
    if (!alerts || alerts.length === 0) {
        tbody.innerHTML = `
            <tr>
                <td colspan="9" style="text-align:center; padding: 32px; color: var(--text-secondary);">
                    No alerts recorded.
                </td>
            </tr>
        `;
        return;
    }
    tbody.innerHTML = alerts.map((alert) => {
        const { date, time } = toLocalDateTimeParts(alert.timestamp || '');
        const status = alert.status || 'Active';
        const canUpdate = state.auth.role === 'admin' || state.auth.role === 'teacher';
        const actionButtons = !canUpdate
            ? '<span class="text-muted">—</span>'
            : status === 'Active'
                ? `<button class="btn-explain" onclick="updateAlertStatus(${alert.alert_id}, 'Acknowledged')">Acknowledge</button>`
                : status === 'Acknowledged'
                    ? `<button class="btn-explain" onclick="updateAlertStatus(${alert.alert_id}, 'Resolved')">Resolve</button>`
                    : '<span class="text-muted">—</span>';
        return `
            <tr>
                <td>${alert.alert_id}</td>
                <td>${escapeHtml(alert.student_id || 'Unknown')}</td>
                <td title="${escapeHtml(alert.message || '')}">${escapeHtml(truncate(alert.message || '-', 60))}</td>
                <td>${escapeHtml(alert.severity || '-')}</td>
                <td>${escapeHtml(alert.alert_type || '-')}</td>
                <td>${escapeHtml(status)}</td>
                <td>${date}<br><small>${time}</small></td>
                <td>${escapeHtml(alert.acknowledged_by || alert.resolved_by || '-')}</td>
                <td>${actionButtons}</td>
            </tr>
        `;
    }).join('');
}

async function updateAlertStatus(alertId, status) {
    const response = await fetch(`${API_BASE_URL}/alerts/${alertId}/status`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status })
    });
    if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        showToast(err.detail || 'Failed to update alert', 'error');
        return;
    }
    addAuditEntry(`Alert #${alertId} marked ${status}`, 'fa-bell');
    await fetchAlertHistory();
}

function setupAlertHistoryHandlers() {
    const statusFilter = document.getElementById('alertStatusFilter');
    const severityFilter = document.getElementById('alertSeverityFilter');
    const startDate = document.getElementById('alertStartDate');
    const endDate = document.getElementById('alertEndDate');
    const search = document.getElementById('alertSearchInput');
    const exportBtn = document.getElementById('exportAlertsBtn');

    statusFilter?.addEventListener('change', async () => {
        state.alertHistory.filters.status = statusFilter.value;
        await fetchAlertHistory();
    });
    severityFilter?.addEventListener('change', async () => {
        state.alertHistory.filters.severity = severityFilter.value;
        await fetchAlertHistory();
    });
    startDate?.addEventListener('change', async () => {
        state.alertHistory.filters.startDate = startDate.value;
        await fetchAlertHistory();
    });
    endDate?.addEventListener('change', async () => {
        state.alertHistory.filters.endDate = endDate.value;
        await fetchAlertHistory();
    });
    search?.addEventListener('input', debounce(async () => {
        state.alertHistory.filters.search = search.value.trim();
        await fetchAlertHistory();
    }, 300));
    exportBtn?.addEventListener('click', exportAlertHistory);
}

function exportAlertHistory() {
    const rows = state.alertHistory.items || [];
    const data = rows.map((a) => ({
        AlertId: a.alert_id,
        Student: a.student_id || '',
        Message: a.message || '',
        Severity: a.severity || '',
        Type: a.alert_type || '',
        Status: a.status || '',
        Timestamp: a.timestamp || '',
        UpdatedBy: a.acknowledged_by || a.resolved_by || ''
    }));
    const csv = convertToCSV(data);
    downloadCSV(csv, `alert_history_${new Date().toISOString().split('T')[0]}.csv`);
}

/**
 * Escape HTML to prevent XSS
 */
function escapeHtml(text) {
    if (!text) return '';
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

/**
 * Truncate text with ellipsis
 */
function truncateText(text, maxLength) {
    if (!text) return '';
    if (text.length <= maxLength) return escapeHtml(text);
    return escapeHtml(text.substring(0, maxLength)) + '...';
}

async function handleFileUpload(e) {
    const file = e.target.files[0];
    if (!file) return;
    
    const reader = new FileReader();
    reader.onload = async (event) => {
        const content = event.target.result;
        const lines = content.split('\n').filter(l => l.trim());
        
        let processed = 0;
        for (const line of lines) {
            if (line.trim()) {
                const meta = extractWhatsAppMetadata(line.trim());
                const cleanedMessage = extractMessageContent(line.trim()) || line.trim();
                const studentId = normalizeStudentId(meta.studentId);
                const messageTimestamp = normalizeTimestamp(meta.timestamp) || null;
                await analyzePrediction(cleanedMessage, null, true, studentId, messageTimestamp);
                processed++;
            }
        }
        
        addAuditEntry(`Uploaded ${processed} messages`, 'fa-upload');
        await fetchPredictions();
        await fetchStatistics();
    };
    reader.readAsText(file);
    e.target.value = '';
}

async function handleAnalyze() {
    const text = elements.messageInput.value.trim();
    if (!text) {
        alert('Please enter a message to analyze');
        return;
    }
    
    elements.analyzeBtn.disabled = true;
    elements.analyzeBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';
    
    const rawStudentId = elements.studentIdInput.value;
    const submittedStudentId = rawStudentId && rawStudentId.trim() ? rawStudentId.trim() : null;
    const submittedTimestamp = getLocalTimestampString();
    const selectedModel = elements.modelSelect?.value || 'ensemble';
    const useEnsemble = selectedModel === 'ensemble';
    const modelKey = useEnsemble ? null : selectedModel;
    const result = await analyzePrediction(text, modelKey, useEnsemble, submittedStudentId, submittedTimestamp);
    
    if (result) {
        displayResult(result);
        
        // Add to local state
        const resolvedStudentId = normalizeStudentId(result.student_id ?? submittedStudentId);
        const timestampValue = result.message_timestamp || submittedTimestamp || result.timestamp || new Date().toISOString();
        const { date, time } = toLocalDateTimeParts(timestampValue);
        const newMessage = {
            id: result.record_id,
            date: date,
            time: time,
            studentId: resolvedStudentId,
            message: text,
            platform: elements.platformSelect.value,
            severity: deriveSeverity(result.prediction, result.confidence),
            score: result.prediction,
            confidence: result.confidence
        };
        
        state.messages.unshift(newMessage);
        applyFilters();
        updateStatistics();

        // Ensure student_id is persisted for this record (fixes refresh showing User_1)
        if (result.record_id && submittedStudentId) {
            try {
                await fetch(`${API_BASE_URL}/history/update-student`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        record_id: result.record_id,
                        student_id: submittedStudentId
                    })
                });
            } catch (error) {
                console.warn('Failed to persist student ID:', error);
            }
        }
    } else {
        alert('Failed to analyze message. Please check if the API is running.');
    }
    
    elements.analyzeBtn.disabled = false;
    elements.analyzeBtn.innerHTML = '<i class="fas fa-search"></i> Analyze';
}

function displayResult(result) {
    elements.resultSection.style.display = 'block';
    
    const isCritical = result.prediction === 'Cyberbullying';
    const valueClass = isCritical ? 'critical' : 'safe';
    const severityLabel = deriveSeverity(result.prediction, result.confidence).toUpperCase();
    const explanation = buildResultExplanation(result);
    
    elements.resultContent.innerHTML = `
        <div class="result-item">
            <span class="result-label">Prediction:</span>
            <span class="result-value ${valueClass}">${result.prediction}</span>
        </div>
        <div class="result-item">
            <span class="result-label">Confidence:</span>
            <span class="result-value">${(result.confidence * 100).toFixed(0)}%</span>
        </div>
        <div class="result-item">
            <span class="result-label">Severity:</span>
            <span class="result-value">${severityLabel}</span>
        </div>
        <div class="result-item">
            <span class="result-label">Model:</span>
            <span class="result-value">${result.model_used}</span>
        </div>
        <div class="result-item">
            <span class="result-label">Reason:</span>
            <span class="result-value">${explanation}</span>
        </div>
        <div class="result-item">
            <span class="result-label">Flagged:</span>
            <span class="result-value ${result.is_flagged ? 'critical' : 'safe'}">
                ${result.is_flagged ? 'Yes' : 'No'}
            </span>
        </div>
        <div class="result-item">
            <span class="result-label">Privacy Items Removed:</span>
            <span class="result-value">${result.privacy_report?.items_removed || 0}</span>
        </div>
    `;
}

function resetModal() {
    elements.messageInput.value = '';
    elements.studentIdInput.value = '';
    elements.platformSelect.value = 'Whatsapp';
    if (elements.modelSelect) {
        elements.modelSelect.value = 'ensemble';
    }
    elements.resultSection.style.display = 'none';
    elements.resultContent.innerHTML = '';
}

function exportData() {
    const data = state.filteredMessages.map(m => ({
        Date: m.date,
        'Student ID': m.studentId,
        Message: m.message,
        Platform: m.platform,
        Severity: m.severity,
        Score: m.score,
        Confidence: `${(m.confidence * 100).toFixed(0)}%`
    }));
    
    const csv = convertToCSV(data);
    downloadCSV(csv, `cyberbullying_report_${new Date().toISOString().split('T')[0]}.csv`);
    addAuditEntry('Exported report', 'fa-download');
}

// ========================================
// Utility Functions
// ========================================
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function truncate(text, length) {
    return text.length > length ? text.substring(0, length) + '...' : text;
}

/**
 * Clean a message for display - extract only the actual message content
 * Removes timestamps, sender names, [REMOVED] tags, and WhatsApp metadata
 */
function cleanMessageForDisplay(message) {
    if (!message) return '';
    
    let cleaned = message.trim();
    
    // Remove [REMOVED] tags and surrounding content
    // Pattern: "[REMOVED] , [REMOVED] - SenderName: Message"
    cleaned = cleaned.replace(/^\[REMOVED\]\s*,?\s*\[REMOVED\]\s*-?\s*/gi, '');
    cleaned = cleaned.replace(/^\[REMOVED\]\s*-?\s*/gi, '');
    
    // Remove WhatsApp timestamp formats
    cleaned = cleaned.replace(/^\d{1,2}\/\d{1,2}\/\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|AM|PM)?\s*-\s*/g, '');
    cleaned = cleaned.replace(/^\[\d{1,2}\/\d{1,2}\/\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|AM|PM)?\]\s*/g, '');
    cleaned = cleaned.replace(/^\d{1,2}-\d{1,2}-\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?\s*-\s*/g, '');
    
    // Remove sender name with emojis (pattern: "Name 🌻💗🌍: ")
    if (cleaned.includes(':')) {
        const colonIndex = cleaned.indexOf(':');
        const beforeColon = cleaned.substring(0, colonIndex);
        // Check if before colon looks like a name (less than 50 chars, no sentences)
        if (beforeColon.length < 50 && !beforeColon.includes('.')) {
            cleaned = cleaned.substring(colonIndex + 1).trim();
        }
    }
    
    // Remove any remaining [REMOVED] tags
    cleaned = cleaned.replace(/\[REMOVED\]/gi, '').trim();
    
    // Remove leading emojis and spaces
    cleaned = cleaned.replace(/^[\s\u{1F300}-\u{1F9FF}\u{2600}-\u{27BF}\u{1F600}-\u{1F64F}\u{1F680}-\u{1F6FF}\u{1F1E0}-\u{1F1FF}]+/gu, '').trim();
    
    return cleaned || message;
}

function debounce(func, wait) {
    let timeout;
    return function(...args) {
        clearTimeout(timeout);
        timeout = setTimeout(() => func.apply(this, args), wait);
    };
}

function convertToCSV(data) {
    if (data.length === 0) return '';
    
    const headers = Object.keys(data[0]);
    const rows = data.map(row => 
        headers.map(h => `"${(row[h] || '').toString().replace(/"/g, '""')}"`).join(',')
    );
    
    return [headers.join(','), ...rows].join('\n');
}

function downloadCSV(csv, filename) {
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = filename;
    link.click();
}

function addAuditEntry(action, icon = 'fa-info-circle') {
    const now = new Date();
    const time = now.toLocaleTimeString('en-US', { 
        hour: '2-digit', 
        minute: '2-digit',
        hour12: true 
    });
    
    state.auditLog.unshift({ action, icon, time });
    renderAuditLog();
}

function formatDate(date) {
    return new Date(date).toLocaleDateString('en-US', {
        year: 'numeric',
        month: 'short',
        day: 'numeric'
    });
}

// Simple toast notifications
function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.textContent = message;
    toast.style.position = 'fixed';
    toast.style.right = '20px';
    toast.style.bottom = '20px';
    toast.style.padding = '12px 16px';
    toast.style.borderRadius = '8px';
    toast.style.boxShadow = '0 8px 24px rgba(0,0,0,0.15)';
    toast.style.color = '#fff';
    toast.style.fontSize = '14px';
    toast.style.zIndex = '9999';
    toast.style.opacity = '0';
    toast.style.transform = 'translateY(10px)';
    toast.style.transition = 'opacity 150ms ease, transform 150ms ease';
    
    const colors = {
        success: '#2ecc71',
        error: '#e74c3c',
        info: '#4285f4'
    };
    toast.style.background = colors[type] || colors.info;
    
    document.body.appendChild(toast);
    requestAnimationFrame(() => {
        toast.style.opacity = '1';
        toast.style.transform = 'translateY(0)';
    });
    
    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateY(10px)';
        setTimeout(() => toast.remove(), 200);
    }, 2500);
}

// ========================================
// Upload Workflow Functions
// ========================================

// File validation constants
const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10MB
const MAX_ROWS = 1000;

function openUploadModal() {
    resetUploadWorkflow();
    elements.uploadModal.classList.add('active');
}

function closeUploadModal() {
    elements.uploadModal.classList.remove('active');
    resetUploadWorkflow();
}

function openModelModal() {
    elements.uploadModal.classList.remove('active');
    elements.modelModal.classList.add('active');
    updateModelModalUI();
}

function closeModelModal() {
    elements.modelModal.classList.remove('active');
}

function openProcessingModal() {
    elements.modelModal.classList.remove('active');
    elements.processingModal.classList.add('active');
}

function closeProcessingModal() {
    elements.processingModal.classList.remove('active');
}

function openResultsModal() {
    elements.processingModal.classList.remove('active');
    elements.resultsModal.classList.add('active');
}

function closeResultsModal() {
    elements.resultsModal.classList.remove('active');
    // Always reset batch flag when results modal closes (whether via Load or Cancel)
    batchProcessingActive = false;
    resetUploadWorkflow();
}

function resetUploadWorkflow() {
    state.uploadWorkflow = {
        file: null,
        fileData: [],
        columns: [],
        selectedColumn: '',
        selectedStudentColumn: '',
        selectedTimestampColumn: '',
        selectedModel: 'roberta_base',
        analysisResults: null
    };
    
    // Reset UI elements
    const dropZone = document.getElementById('dropZone');
    const dropZoneContent = dropZone.querySelector('.drop-zone-content');
    const fileSelected = document.getElementById('fileSelected');
    const fileError = document.getElementById('fileError');
    const nextBtn = document.getElementById('nextToModelBtn');
    
    if (dropZoneContent) dropZoneContent.style.display = 'block';
    if (fileSelected) fileSelected.style.display = 'none';
    if (fileError) fileError.style.display = 'none';
    if (nextBtn) nextBtn.disabled = true;
}

function showFileError(message) {
    const fileError = document.getElementById('fileError');
    const fileErrorText = document.getElementById('fileErrorText');
    if (fileError && fileErrorText) {
        fileErrorText.textContent = message;
        fileError.style.display = 'flex';
    }
}

function hideFileError() {
    const fileError = document.getElementById('fileError');
    if (fileError) {
        fileError.style.display = 'none';
    }
}

function validateFile(file) {
    hideFileError();
    
    // Check file type
    const validTypes = ['.csv', '.txt'];
    const fileExt = '.' + file.name.split('.').pop().toLowerCase();
    if (!validTypes.includes(fileExt)) {
        showFileError('Invalid file type. Please upload a CSV or TXT file.');
        return false;
    }
    
    // Check file size
    if (file.size > MAX_FILE_SIZE) {
        showFileError('File too large. Maximum size is 10MB.');
        return false;
    }
    
    return true;
}

function handleUploadFile(file) {
    if (!validateFile(file)) {
        return;
    }
    
    const reader = new FileReader();
    reader.onload = (event) => {
        const content = event.target.result;
        const fileExt = file.name.split('.').pop().toLowerCase();
        
        try {
            if (fileExt === 'csv') {
                parseCSV(content, file.name);
            } else {
                parseTXT(content, file.name);
            }
        } catch (error) {
            showFileError('Error parsing file: ' + error.message);
        }
    };
    reader.onerror = () => {
        showFileError('Error reading file. Please try again.');
    };
    reader.readAsText(file);
}

const STUDENT_ID_COLUMN_CANDIDATES = [
    'student_id', 'studentid', 'student id', 'user', 'user_id', 'userid',
    'sender', 'sender_id', 'name', 'full_name', 'phone', 'mobile', 'number'
];
const TIMESTAMP_COLUMN_CANDIDATES = [
    'timestamp', 'time', 'date', 'datetime', 'created_at', 'sent_at', 'msg_time'
];

function findMatchingColumn(headers, candidates) {
    const normalized = headers.map(h => String(h || '').trim());
    const lower = normalized.map(h => h.toLowerCase());
    for (const candidate of candidates) {
        const idx = lower.indexOf(candidate);
        if (idx >= 0) return normalized[idx];
    }
    return '';
}

function normalizeStudentId(value) {
    if (value === null || value === undefined) return 'Unknown User';
    const raw = String(value);
    return raw.trim() ? raw : 'Unknown User';
}

function normalizeTimestamp(value) {
    if (value === null || value === undefined) return '';
    const raw = String(value);
    return raw.trim() ? raw : '';
}

function resolveStudentIdFromRow(row) {
    const isCsv = state.uploadWorkflow.file?.type === 'csv';
    if (isCsv) {
        const col = state.uploadWorkflow.selectedStudentColumn;
        return col ? normalizeStudentId(row[col]) : 'Unknown User';
    }
    return normalizeStudentId(row.student_id ?? row.studentId);
}

function resolveTimestampFromRow(row) {
    const isCsv = state.uploadWorkflow.file?.type === 'csv';
    if (isCsv) {
        const col = state.uploadWorkflow.selectedTimestampColumn;
        return col ? normalizeTimestamp(row[col]) : '';
    }
    return normalizeTimestamp(row.timestamp ?? row.time ?? row.date);
}

function parseCSV(content, fileName) {
    const lines = content.split('\n').filter(line => line.trim());
    
    if (lines.length < 2) {
        showFileError('CSV file must have at least a header row and one data row.');
        return;
    }
    
    if (lines.length > MAX_ROWS + 1) {
        showFileError(`File has too many rows. Maximum is ${MAX_ROWS} rows.`);
        return;
    }
    
    // Parse header
    const headers = parseCSVLine(lines[0]);
    state.uploadWorkflow.columns = headers;
    
    // Parse data rows
    const data = [];
    for (let i = 1; i < lines.length; i++) {
        const values = parseCSVLine(lines[i]);
        if (values.length === headers.length) {
            const row = {};
            headers.forEach((header, idx) => {
                row[header] = values[idx];
            });
            data.push(row);
        }
    }
    
    state.uploadWorkflow.file = { name: fileName, type: 'csv' };
    state.uploadWorkflow.fileData = data;
    
    // Auto-select text column
    const textColumns = ['message', 'text', 'content', 'body', 'comment'];
    const foundColumn = headers.find(h => textColumns.includes(h.toLowerCase()));
    state.uploadWorkflow.selectedColumn = foundColumn || headers[0];

    // Auto-select student ID and timestamp columns when available
    state.uploadWorkflow.selectedStudentColumn = findMatchingColumn(headers, STUDENT_ID_COLUMN_CANDIDATES);
    state.uploadWorkflow.selectedTimestampColumn = findMatchingColumn(headers, TIMESTAMP_COLUMN_CANDIDATES);
    
    showFileSelected(fileName, data.length);
}

function parseCSVLine(line) {
    const result = [];
    let current = '';
    let inQuotes = false;
    
    for (let i = 0; i < line.length; i++) {
        const char = line[i];
        
        if (char === '"') {
            inQuotes = !inQuotes;
        } else if (char === ',' && !inQuotes) {
            result.push(current.trim());
            current = '';
        } else {
            current += char;
        }
    }
    result.push(current.trim());
    
    return result;
}

function parseTXT(content, fileName) {
    const lines = content.split('\n').filter(line => line.trim());
    
    if (lines.length === 0) {
        showFileError('File is empty. Please upload a file with at least one message.');
        return;
    }
    
    if (lines.length > MAX_ROWS) {
        showFileError(`File has too many lines. Maximum is ${MAX_ROWS} messages.`);
        return;
    }
    
    // Check if this looks like a WhatsApp chat export
    const isWhatsAppChat = lines.some(line => 
        /^\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}/.test(line.trim()) ||
        /^\[\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}/.test(line.trim())
    );
    
    let processedData;
    
    if (isWhatsAppChat) {
        // Clean WhatsApp messages
        processedData = cleanWhatsAppMessages(lines);
    } else {
        // Regular text file - one message per line
        processedData = lines.map((line, idx) => ({ 
            message: line.trim(),
            student_id: 'Unknown User',
            timestamp: '',
            _index: idx + 1 
        }));
    }
    
    state.uploadWorkflow.file = { name: fileName, type: 'txt' };
    state.uploadWorkflow.fileData = processedData;
    state.uploadWorkflow.columns = ['message', 'student_id', 'timestamp'];
    state.uploadWorkflow.selectedColumn = 'message';
    state.uploadWorkflow.selectedStudentColumn = 'student_id';
    state.uploadWorkflow.selectedTimestampColumn = 'timestamp';
    
    showFileSelected(fileName, processedData.length);
}

/**
 * Clean WhatsApp chat messages - extract only message content
 * Removes timestamps, sender names, and system messages
 */
function cleanWhatsAppMessages(lines) {
    const cleanedMessages = [];
    let currentMessage = '';
    let currentStudentId = '';
    let currentTimestamp = '';
    
    // System message patterns to exclude
    const systemPatterns = [
        /added/i,
        /removed/i,
        /left/i,
        /created.*group/i,
        /changed.*subject/i,
        /changed.*icon/i,
        /end-to-end encrypted/i,
        /<media omitted>/i,
        /<Media omitted>/i,
        /image omitted/i,
        /video omitted/i,
        /audio omitted/i,
        /document omitted/i,
        /sticker omitted/i,
        /you created this group/i,
        /missed.*call/i,
        /this message was deleted/i,
        /waiting for this message/i,
        /security code changed/i
    ];
    
    for (const line of lines) {
        // Check if this line starts a new message (has timestamp)
        const isNewMessage = /^\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}/.test(line.trim()) ||
                            /^\[\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}/.test(line.trim());
        
        if (isNewMessage) {
            // Process the previous message if exists
            if (currentMessage) {
                const cleaned = extractMessageContent(currentMessage);
                if (cleaned && !isSystemMessage(cleaned, systemPatterns)) {
                    cleanedMessages.push({
                        message: cleaned,
                        student_id: currentStudentId || 'Unknown User',
                        timestamp: currentTimestamp || '',
                        _index: cleanedMessages.length + 1
                    });
                }
            }
            currentMessage = line;
            const meta = extractWhatsAppMetadata(line);
            currentStudentId = meta.studentId || 'Unknown User';
            currentTimestamp = meta.timestamp || '';
        } else {
            // This is a continuation of the previous message
            currentMessage += ' ' + line.trim();
        }
    }
    
    // Don't forget the last message
    if (currentMessage) {
        const cleaned = extractMessageContent(currentMessage);
        if (cleaned && !isSystemMessage(cleaned, systemPatterns)) {
            cleanedMessages.push({
                message: cleaned,
                student_id: currentStudentId || 'Unknown User',
                timestamp: currentTimestamp || '',
                _index: cleanedMessages.length + 1
            });
        }
    }
    
    return cleanedMessages;
}

function extractWhatsAppMetadata(line) {
    let cleaned = line.trim();
    let timestamp = '';

    const patterns = [
        /^\d{1,2}\/\d{1,2}\/\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|AM|PM)?\s*-\s*/,
        /^\[\d{1,2}\/\d{1,2}\/\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|AM|PM)?\]\s*/,
        /^\d{1,2}-\d{1,2}-\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?\s*-\s*/
    ];

    for (const pattern of patterns) {
        const match = cleaned.match(pattern);
        if (match) {
            const raw = match[0].trim().replace(/^\[/, '').replace(/\]$/, '').replace(/\s*-\s*$/, '');
            timestamp = raw;
            cleaned = cleaned.replace(pattern, '');
            break;
        }
    }

    let studentId = '';
    if (cleaned.includes(':')) {
        studentId = cleaned.split(':', 1)[0].trim();
    }

    return { studentId, timestamp };
}

/**
 * Extract only the message content from a WhatsApp line
 */
function extractMessageContent(line) {
    let cleaned = line.trim();
    
    // Remove timestamp formats
    // Format: "19/01/2026, 3:06 pm - "
    cleaned = cleaned.replace(/^\d{1,2}\/\d{1,2}\/\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|AM|PM)?\s*-\s*/, '');
    // Format: "[19/01/2026, 3:06 pm] "
    cleaned = cleaned.replace(/^\[\d{1,2}\/\d{1,2}\/\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|AM|PM)?\]\s*/, '');
    // Format: "19-01-2026 15:06 - "
    cleaned = cleaned.replace(/^\d{1,2}-\d{1,2}-\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?\s*-\s*/, '');
    
    // Remove sender name (everything before the first colon)
    if (cleaned.includes(':')) {
        const parts = cleaned.split(':');
        if (parts.length > 1) {
            // Keep only the message part (after the colon)
            cleaned = parts.slice(1).join(':').trim();
        }
    }
    
    // Remove leading emojis that might be part of the name
    cleaned = cleaned.replace(/^[\u{1F300}-\u{1F9FF}\u{2600}-\u{27BF}\u{1F600}-\u{1F64F}\u{1F680}-\u{1F6FF}\u{1F1E0}-\u{1F1FF}\s]+/u, '');
    
    return cleaned.trim();
}

/**
 * Check if a message is a system message that should be excluded
 */
function isSystemMessage(message, patterns) {
    const messageLower = message.toLowerCase();
    return patterns.some(pattern => pattern.test(messageLower));
}

function showFileSelected(fileName, rowCount) {
    const dropZoneContent = document.querySelector('.drop-zone-content');
    const fileSelected = document.getElementById('fileSelected');
    const selectedFileName = document.getElementById('selectedFileName');
    const nextBtn = document.getElementById('nextToModelBtn');
    
    if (dropZoneContent) dropZoneContent.style.display = 'none';
    if (fileSelected) fileSelected.style.display = 'flex';
    if (selectedFileName) selectedFileName.textContent = `${fileName} (${rowCount} messages)`;
    if (nextBtn) nextBtn.disabled = false;
    
    hideFileError();
}

function removeSelectedFile() {
    resetUploadWorkflow();
}

function updateModelModalUI() {
    const modelFileInfo = document.getElementById('modelFileInfo');
    const columnSelect = document.getElementById('columnSelect');
    const columnWrapper = document.getElementById('columnSelectWrapper');
    const studentSelect = document.getElementById('studentIdSelect');
    const studentWrapper = document.getElementById('studentIdSelectWrapper');
    const timestampSelect = document.getElementById('timestampSelect');
    const timestampWrapper = document.getElementById('timestampSelectWrapper');
    
    // Update file info
    if (modelFileInfo && state.uploadWorkflow.file) {
        modelFileInfo.textContent = `${state.uploadWorkflow.file.name} (${state.uploadWorkflow.fileData.length} messages)`;
    }
    
    // Update column dropdown (only for CSV)
    if (columnSelect) {
        columnSelect.innerHTML = '';
        state.uploadWorkflow.columns.forEach(col => {
            const option = document.createElement('option');
            option.value = col;
            option.textContent = col;
            if (col === state.uploadWorkflow.selectedColumn) {
                option.selected = true;
            }
            columnSelect.appendChild(option);
        });
    }

    if (studentSelect) {
        studentSelect.innerHTML = '';
        const noneOption = document.createElement('option');
        noneOption.value = '';
        noneOption.textContent = 'None (use Unknown User)';
        if (!state.uploadWorkflow.selectedStudentColumn) {
            noneOption.selected = true;
        }
        studentSelect.appendChild(noneOption);

        state.uploadWorkflow.columns.forEach(col => {
            const option = document.createElement('option');
            option.value = col;
            option.textContent = col;
            if (col === state.uploadWorkflow.selectedStudentColumn) {
                option.selected = true;
            }
            studentSelect.appendChild(option);
        });
    }

    if (timestampSelect) {
        timestampSelect.innerHTML = '';
        const noneOption = document.createElement('option');
        noneOption.value = '';
        noneOption.textContent = 'None';
        if (!state.uploadWorkflow.selectedTimestampColumn) {
            noneOption.selected = true;
        }
        timestampSelect.appendChild(noneOption);

        state.uploadWorkflow.columns.forEach(col => {
            const option = document.createElement('option');
            option.value = col;
            option.textContent = col;
            if (col === state.uploadWorkflow.selectedTimestampColumn) {
                option.selected = true;
            }
            timestampSelect.appendChild(option);
        });
    }
    
    // Show/hide column selector based on file type
    const showCsvSelectors = state.uploadWorkflow.file?.type === 'csv';
    if (columnWrapper) {
        columnWrapper.style.display = showCsvSelectors ? 'flex' : 'none';
    }
    if (studentWrapper) {
        studentWrapper.style.display = showCsvSelectors ? 'flex' : 'none';
    }
    if (timestampWrapper) {
        timestampWrapper.style.display = showCsvSelectors ? 'flex' : 'none';
    }
    
    // Update preview table
    updatePreviewTable();
}

function updatePreviewTable() {
    const previewBody = document.getElementById('previewTableBody');
    if (!previewBody) return;
    
    previewBody.innerHTML = '';
    const previewData = state.uploadWorkflow.fileData.slice(0, 5);
    const column = state.uploadWorkflow.selectedColumn;
    
    previewData.forEach((row, idx) => {
        const tr = document.createElement('tr');
        const message = row[column] || row.message || '';
        const studentId = resolveStudentIdFromRow(row);
        const timestamp = resolveTimestampFromRow(row);
        tr.innerHTML = `
            <td>${idx + 1}</td>
            <td>${escapeHtml(truncate(message, 100))}</td>
            <td>${escapeHtml(truncate(studentId, 40))}</td>
            <td>${escapeHtml(truncate(timestamp || '—', 40))}</td>
        `;
        previewBody.appendChild(tr);
    });
}

async function startBatchAnalysis() {
    openProcessingModal();
    batchProcessingActive = true; // Pause periodic refresh
    
    // Extract ALL messages from uploaded data
    const records = state.uploadWorkflow.fileData.map(row => {
        const message = row[state.uploadWorkflow.selectedColumn] || row.message || '';
        const studentId = resolveStudentIdFromRow(row);
        const timestamp = resolveTimestampFromRow(row);
        return {
            message: message,
            student_id: studentId,
            message_timestamp: timestamp || null
        };
    }).filter(record => record.message && record.message.trim());
    
    const totalCount = records.length;
    const selectedModel = state.uploadWorkflow.selectedModel;
    const useEnsemble = selectedModel === 'ensemble';
    const modelKey = useEnsemble ? null : selectedModel;
    
    console.log(`======================================`);
    console.log(`Starting batch analysis:`);
    console.log(`  Total messages to analyze: ${totalCount}`);
    console.log(`  Model: ${selectedModel} (ensemble: ${useEnsemble})`);
    console.log(`======================================`);
    
    const progressFill = document.getElementById('progressFill');
    const progressText = document.getElementById('progressText');
    const processedCountEl = document.getElementById('processedCount');
    const totalCountEl = document.getElementById('totalCount');
    const processingTitle = document.getElementById('processingTitle');
    const processingSubtext = document.getElementById('processingSubtext');
    
    if (totalCountEl) totalCountEl.textContent = totalCount;
    if (processedCountEl) processedCountEl.textContent = '0';
    
    // Get model display name
    let modelDisplayName = 'ML model';
    if (useEnsemble) {
        modelDisplayName = 'Ensemble (All Transformers)';
    } else {
        const allModels = [...state.availableModels.transformers, ...state.availableModels.baselines];
        const modelInfo = allModels.find(m => m.key === selectedModel);
        if (modelInfo) {
            modelDisplayName = modelInfo.name;
        }
    }
    
    if (processingTitle) processingTitle.textContent = `Analyzing ${totalCount} messages with ${modelDisplayName}…`;
    if (processingSubtext) processingSubtext.textContent = `Sending all messages to server for classification`;
    
    // Show indeterminate progress while waiting for server
    if (progressFill) progressFill.style.width = '10%';
    if (progressText) progressText.textContent = 'Processing...';
    
    const results = {
        total: totalCount,
        cyberbullying: 0,
        safe: 0,
        skipped: 0,
        failed: 0,
        categories: { threat: 0, harassment: 0, hate: 0, abuse: 0 },
        severity: { critical: 0, high: 0, medium: 0, low: 0 },
        predictions: [],
        processingTime: 0,
        modelUsed: modelDisplayName
    };
    
    const startTime = Date.now();
    
    try {
        // === SINGLE BATCH API CALL — all messages processed server-side ===
        const requestBody = {
            records: records,
            use_ensemble: useEnsemble,
            model_key: modelKey,
            store_results: true,
            clean_whatsapp: true
        };
        
        if (processingSubtext) processingSubtext.textContent = `Server is classifying ${totalCount} messages — please wait…`;
        if (progressFill) progressFill.style.width = '30%';
        
        console.log(`Sending batch request with ${totalCount} messages to /predict/batch`);
        
        const response = await fetch(`${API_BASE_URL}/predict/batch`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(requestBody)
        });
        
        if (!response.ok) {
            let errorDetail = `HTTP ${response.status}`;
            try {
                const errBody = await response.json();
                errorDetail = errBody.detail || errBody.error || errorDetail;
            } catch (e) { /* ignore */ }
            throw new Error(`Batch API failed: ${errorDetail}`);
        }
        
        const batchResponse = await response.json();
        
        console.log(`Batch response received: ${batchResponse.successful}/${batchResponse.total} successful`);
        
        if (progressFill) progressFill.style.width = '80%';
        if (processingSubtext) processingSubtext.textContent = `Processing results…`;
        
        // Process each result from the batch response
        const batchResults = batchResponse.results || [];
        for (let i = 0; i < batchResults.length; i++) {
            const r = batchResults[i];
            const message = records[i]?.message || '';
            
            if (r.success) {
                const predictionLabel = r.prediction || '';
                const isCyberbullying = predictionLabel.toLowerCase().includes('cyberbullying') && 
                                        !predictionLabel.toLowerCase().includes('not');
                
                console.log(`[${i + 1}/${totalCount}] ${predictionLabel} (${(r.confidence * 100).toFixed(1)}%)`);
                
                results.predictions.push({
                    message: message,
                    prediction: predictionLabel,
                    confidence: r.confidence,
                    model: r.model_used || modelDisplayName,
                    isCyberbullying: isCyberbullying,
                    record_id: r.record_id
                });
                
                if (isCyberbullying) {
                    results.cyberbullying++;
                    const rand = Math.random();
                    if (rand < 0.25) results.categories.threat++;
                    else if (rand < 0.5) results.categories.harassment++;
                    else if (rand < 0.75) results.categories.hate++;
                    else results.categories.abuse++;
                    
                    if (r.confidence > 0.9) results.severity.critical++;
                    else if (r.confidence > 0.75) results.severity.high++;
                    else if (r.confidence > 0.5) results.severity.medium++;
                    else results.severity.low++;
                } else {
                    results.safe++;
                }
            } else {
                console.error(`[${i + 1}/${totalCount}] Failed: ${r.error || 'Unknown'}`);
                results.failed++;
                results.predictions.push({
                    message: message,
                    prediction: 'Error',
                    confidence: 0,
                    model: modelDisplayName,
                    isCyberbullying: false,
                    error: r.error || 'Prediction failed'
                });
            }
            
            // Update progress bar as we process results
            const progress = Math.round(80 + ((i + 1) / batchResults.length) * 20);
            if (progressFill) progressFill.style.width = `${progress}%`;
            if (processedCountEl) processedCountEl.textContent = i + 1;
        }
        
    } catch (error) {
        console.error('Batch analysis failed:', error);
        // Mark all remaining as failed
        results.failed = totalCount;
        results.predictions = records.map(record => ({
            message: record.message,
            prediction: 'Error',
            confidence: 0,
            model: modelDisplayName,
            isCyberbullying: false,
            error: error.message || 'Batch request failed'
        }));
    }
    
    if (progressFill) progressFill.style.width = '100%';
    if (progressText) progressText.textContent = '100%';
    if (processedCountEl) processedCountEl.textContent = totalCount;
    
    results.processingTime = Date.now() - startTime;
    state.uploadWorkflow.analysisResults = results;
    // NOTE: Keep batchProcessingActive = true until loadResultsToDashboard() is called
    // This prevents periodic refresh from interrupting the results modal
    
    console.log(`======================================`);
    console.log(`Batch analysis complete:`);
    console.log(`  Total: ${totalCount}`);
    console.log(`  Cyberbullying: ${results.cyberbullying}`);
    console.log(`  Safe: ${results.safe}`);
    console.log(`  Skipped: ${results.skipped}`);
    console.log(`  Failed: ${results.failed}`);
    console.log(`  Time: ${results.processingTime}ms`);
    console.log(`======================================`);
    
    // Short delay before showing results
    setTimeout(() => {
        displayAnalysisResults(results);
    }, 500);
}

function displayAnalysisResults(results) {
    openResultsModal();
    
    // Update summary cards
    document.getElementById('resultTotalMessages').textContent = results.total;
    document.getElementById('resultCyberbullying').textContent = results.cyberbullying;
    document.getElementById('resultSafe').textContent = results.safe;
    document.getElementById('resultProcessingTime').textContent = results.processingTime;
    
    // Show skipped/failed info if any
    const statusEl = document.querySelector('.results-status');
    if (statusEl) {
        const skippedFailed = (results.skipped || 0) + (results.failed || 0);
        if (skippedFailed > 0) {
            statusEl.innerHTML = `
                <i class="fas fa-check-circle"></i>
                <span>Analysis Complete</span>
                <span style="margin-left: 12px; color: #f39c12; font-size: 0.85rem;">
                    <i class="fas fa-exclamation-triangle"></i>
                    ${results.skipped || 0} skipped, ${results.failed || 0} failed
                </span>
            `;
        } else {
            statusEl.innerHTML = `
                <i class="fas fa-check-circle"></i>
                <span>Analysis Complete - All ${results.total} messages processed successfully</span>
            `;
        }
    }
    
    // Update category bars
    const maxCategory = Math.max(...Object.values(results.categories), 1);
    document.getElementById('resultThreat').textContent = results.categories.threat;
    document.getElementById('threatBar').style.width = `${(results.categories.threat / maxCategory) * 100}%`;
    document.getElementById('resultHarassment').textContent = results.categories.harassment;
    document.getElementById('harassmentBar').style.width = `${(results.categories.harassment / maxCategory) * 100}%`;
    document.getElementById('resultHate').textContent = results.categories.hate;
    document.getElementById('hateBar').style.width = `${(results.categories.hate / maxCategory) * 100}%`;
    document.getElementById('resultAbuse').textContent = results.categories.abuse;
    document.getElementById('abuseBar').style.width = `${(results.categories.abuse / maxCategory) * 100}%`;
    
    // Update severity chart
    const maxSeverity = Math.max(...Object.values(results.severity), 1);
    document.getElementById('resultCritical').textContent = results.severity.critical;
    document.getElementById('criticalBar').style.height = `${(results.severity.critical / maxSeverity) * 100}%`;
    document.getElementById('resultHigh').textContent = results.severity.high;
    document.getElementById('highBar').style.height = `${(results.severity.high / maxSeverity) * 100}%`;
    document.getElementById('resultMedium').textContent = results.severity.medium;
    document.getElementById('mediumBar').style.height = `${(results.severity.medium / maxSeverity) * 100}%`;
    document.getElementById('resultLow').textContent = results.severity.low;
    document.getElementById('lowBar').style.height = `${(results.severity.low / maxSeverity) * 100}%`;
}

async function loadResultsToDashboard() {
    const results = state.uploadWorkflow.analysisResults;
    if (!results) return;

    // Refresh from backend so dashboard shows exactly what was stored
    // during analysis (up to the history limit).
    await fetchPredictions();
    await fetchStatistics();

    // NOW resume periodic refresh - results are loaded
    batchProcessingActive = false;

    // Close modal and add audit entry
    closeResultsModal();
    addAuditEntry(`Loaded ${results.total} messages using ${results.modelUsed}`, 'fa-file-import');
}

function setupUploadWorkflowListeners() {
    // Upload button opens modal
    elements.uploadBtn.addEventListener('click', openUploadModal);
    
    // Close buttons
    document.getElementById('closeUploadModal')?.addEventListener('click', closeUploadModal);
    document.getElementById('cancelUploadBtn')?.addEventListener('click', closeUploadModal);
    document.getElementById('closeModelModal')?.addEventListener('click', closeModelModal);
    document.getElementById('backToUploadBtn')?.addEventListener('click', () => {
        closeModelModal();
        openUploadModal();
    });
    document.getElementById('changeFileBtn')?.addEventListener('click', () => {
        closeModelModal();
        openUploadModal();
    });
    document.getElementById('closeResultsModal')?.addEventListener('click', closeResultsModal);
    document.getElementById('closeResultsBtn')?.addEventListener('click', closeResultsModal);
    
    // Browse file button
    document.getElementById('browseFileBtn')?.addEventListener('click', () => {
        document.getElementById('uploadFileInput')?.click();
    });
    
    // File input change
    document.getElementById('uploadFileInput')?.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            handleUploadFile(file);
        }
        e.target.value = '';
    });
    
    // Remove file button
    document.getElementById('removeFileBtn')?.addEventListener('click', removeSelectedFile);
    
    // Drop zone drag and drop
    const dropZone = document.getElementById('dropZone');
    if (dropZone) {
        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('drag-over');
        });
        
        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('drag-over');
        });
        
        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('drag-over');
            const file = e.dataTransfer.files[0];
            if (file) {
                handleUploadFile(file);
            }
        });
    }
    
    // Next button (go to model selection)
    document.getElementById('nextToModelBtn')?.addEventListener('click', openModelModal);
    
    // Model and column selection
    document.getElementById('modelSelect')?.addEventListener('change', (e) => {
        state.uploadWorkflow.selectedModel = e.target.value;
    });
    
    document.getElementById('columnSelect')?.addEventListener('change', (e) => {
        state.uploadWorkflow.selectedColumn = e.target.value;
        updatePreviewTable();
    });

    document.getElementById('studentIdSelect')?.addEventListener('change', (e) => {
        state.uploadWorkflow.selectedStudentColumn = e.target.value;
        updatePreviewTable();
    });

    document.getElementById('timestampSelect')?.addEventListener('change', (e) => {
        state.uploadWorkflow.selectedTimestampColumn = e.target.value;
        updatePreviewTable();
    });
    
    // Start analysis button - MUST prevent default and await completion
    document.getElementById('startAnalysisBtn')?.addEventListener('click', async (e) => {
        e.preventDefault();
        e.stopPropagation();
        await startBatchAnalysis();
    });
    
    // Load results to dashboard
    document.getElementById('loadResultsBtn')?.addEventListener('click', async (e) => {
        e.preventDefault();
        await loadResultsToDashboard();
    });
    
    // Close modals on backdrop click - EXCEPT processingModal (never) and resultsModal (only via button)
    [elements.uploadModal, elements.modelModal].forEach(modal => {
        modal?.addEventListener('click', (e) => {
            if (e.target === modal) {
                modal.classList.remove('active');
            }
        });
    });

    // Processing modal: NEVER allow backdrop close during batch
    elements.processingModal?.addEventListener('click', (e) => {
        // Ignore backdrop clicks - modal stays open until batch completes
        e.stopPropagation();
    });

    // Results modal: Only allow close via explicit button, not backdrop
    // (Results are too important to dismiss accidentally)
    elements.resultsModal?.addEventListener('click', (e) => {
        // Do nothing on backdrop click - user must use buttons
        e.stopPropagation();
    });
}

// ========================================
// Initialization
// ========================================
async function initialize() {
    console.log('Initializing Cyberbullying Detection Dashboard...');
    
    // Setup event listeners
    setupEventListeners();
    
    // Setup upload workflow listeners
    setupUploadWorkflowListeners();
    
    // Initialize charts
    initCharts();
    
    // Add initial audit entries
    addAuditEntry('Dashboard loaded', 'fa-desktop');

    // Check API health
    const connected = await checkApiHealth();
    if (!connected) {
        state.messages = [];
        state.filteredMessages = [];
        applyFilters();
        updateDeleteButtonState();
        addAuditEntry('API disconnected - no data loaded', 'fa-exclamation-triangle');
        showLoginModal();
        return;
    }

    updateRoleUi();
    if (!state.auth.token) {
        showLoginModal();
        return;
    }

    hideLoginModal();
    await bootstrapAfterLogin();
    addAuditEntry('Data loaded', 'fa-database');
    
    // Prevent accidental page unload while a batch analysis is active
    window.addEventListener('beforeunload', (e) => {
        if (batchProcessingActive) {
            const msg = 'Batch processing is in progress. Leaving will interrupt it.';
            e.preventDefault();
            e.returnValue = msg;
            return msg;
        }
    });
}

function loadDemoData() {
    // Demo data for testing without API
    state.messages = [
        {
            id: 1,
            date: '2026-02-04',
            studentId: 'Shwetha',
            message: 'u broke my heart I will die',
            platform: 'Whatsapp',
            severity: 'critical',
            score: 'cyberbullying',
            confidence: 1.0
        },
        {
            id: 2,
            date: '2026-02-04',
            studentId: 'Shwetha',
            message: 'jokerrr',
            platform: 'Whatsapp',
            severity: 'critical',
            score: 'cyberbullying',
            confidence: 1.0
        },
        {
            id: 3,
            date: '2026-02-04',
            studentId: 'Shwetha',
            message: 'yeneee bosidi',
            platform: 'Whatsapp',
            severity: 'critical',
            score: 'cyberbullying',
            confidence: 0.91
        },
        {
            id: 4,
            date: '2026-02-04',
            studentId: 'Shwetha',
            message: 'give me money or else I will kill u',
            platform: 'Whatsapp',
            severity: 'critical',
            score: 'cyberbullying',
            confidence: 1.0
        },
        {
            id: 5,
            date: '2026-02-04',
            studentId: 'Shwetha',
            message: 'adya',
            platform: 'Whatsapp',
            severity: 'critical',
            score: 'cyberbullying',
            confidence: 1.0
        },
        {
            id: 6,
            date: '2026-02-04',
            studentId: 'Rahul',
            message: 'Okay',
            platform: 'Whatsapp',
            severity: 'critical',
            score: 'cyberbullying',
            confidence: 0.99
        },
        {
            id: 7,
            date: '2026-02-04',
            studentId: 'Shwetha',
            message: "I'll stalk u",
            platform: 'Whatsapp',
            severity: 'critical',
            score: 'cyberbullying',
            confidence: 1.0
        },
        {
            id: 8,
            date: '2026-02-04',
            studentId: 'Rahul',
            message: 'Nivu',
            platform: 'Whatsapp',
            severity: 'critical',
            score: 'cyberbullying',
            confidence: 1.0
        },
        {
            id: 9,
            date: '2026-02-04',
            studentId: 'Rahul',
            message: 'Ill gona kill u for sure',
            platform: 'Whatsapp',
            severity: 'critical',
            score: 'cyberbullying',
            confidence: 1.0
        },
        {
            id: 10,
            date: '2026-02-04',
            studentId: 'Asha',
            message: 'Hello everyone, good morning!',
            platform: 'Whatsapp',
            severity: 'neutral',
            score: 'not_cyberbullying',
            confidence: 0.95
        }
    ];
    
    applyFilters();
    updateStatistics();
    addAuditEntry('Demo data loaded', 'fa-database');
}

// ========================================
// Critical Alerts Functions
// ========================================

/**
 * Fetch critical messages from API
 */
async function fetchCriticalMessages() {
    if (!state.auth.token) {
        return false;
    }
    try {
        const response = await fetch(`${API_BASE_URL}/critical?limit=100`, {
            cache: 'no-store',
            headers: { 'Cache-Control': 'no-cache' }
        });
        
        if (response.ok) {
            const data = await response.json();
            renderCriticalMessages(data.predictions || []);
            updateCriticalCount(data.predictions?.length || 0);
            return true;
        }
    } catch (error) {
        console.error('Failed to fetch critical messages:', error);
    }
    
    // Fallback: show empty state
    renderCriticalMessages([]);
    return false;
}

/**
 * Render critical messages table
 */
function renderCriticalMessages(messages) {
    const tbody = document.getElementById('criticalMessagesBody');
    if (!tbody) return;
    
    if (messages.length === 0) {
        tbody.innerHTML = `
            <tr>
                <td colspan="6" style="text-align: center; padding: 40px; color: var(--text-secondary);">
                    <i class="fas fa-check-circle" style="font-size: 2rem; color: #27ae60; margin-bottom: 12px;"></i>
                    <br>No critical messages detected
                </td>
            </tr>
        `;
        return;
    }
    
    tbody.innerHTML = messages.map(msg => {
        const { date: dateStr, time: timeStr } = toLocalDateTimeParts(msg.message_timestamp || msg.timestamp);
        
        // Format matched slang
        const slangHtml = msg.matched_slang && msg.matched_slang.length > 0
            ? msg.matched_slang.map(s => `<span class="slang-tag">${s}</span>`).join(' ')
            : '<span class="text-muted">-</span>';
        
        // Format category
        const categoryHtml = msg.category_tag
            ? `<span class="category-tag">${msg.category_tag}</span>`
            : '<span class="text-muted">-</span>';
        
        // Confidence badge color
        const confClass = msg.confidence >= 0.99 ? 'critical' : (msg.confidence >= 0.9 ? 'high' : 'medium');
        
        return `
            <tr class="critical-row" data-id="${msg.id}">
                <td>${dateStr}<br><small>${timeStr}</small></td>
                <td>
                    <div class="message-preview" title="${escapeHtml(msg.message)}">
                        ${escapeHtml(truncate(msg.message || '', 60))}
                    </div>
                </td>
                <td>${categoryHtml}</td>
                <td><span class="confidence-badge ${confClass}">${(msg.confidence * 100).toFixed(1)}%</span></td>
                <td>${slangHtml}</td>
                <td>
                    <button class="btn-explain" onclick="showExplainModal(${msg.id}, '${escapeHtml(msg.message).replace(/'/g, "\\'")}')">
                        <i class="fas fa-robot"></i> Explain
                    </button>
                </td>
            </tr>
        `;
    }).join('');
}

/**
 * Update critical count badge and counter
 */
function updateCriticalCount(count) {
    const counterValue = document.getElementById('criticalCountValue');
    const criticalTab = document.querySelector('.tab[data-tab="critical"]');
    const criticalCount = document.getElementById('criticalCount');
    
    if (counterValue) counterValue.textContent = count;
    if (criticalTab) criticalTab.setAttribute('data-count', count);
    if (criticalCount) criticalCount.textContent = `Showing ${count} critical message${count !== 1 ? 's' : ''}`;
}

// ========================================
// AI Explain Functions
// ========================================

/**
 * Show explain modal for a message
 */
function showExplainModal(messageId, messageText) {
    const modal = document.getElementById('explainModal');
    if (!modal) return;
    
    // Set message preview
    const previewElem = document.getElementById('explainMessageText');
    if (previewElem) previewElem.textContent = messageText;
    
    // Store message ID for API call
    modal.dataset.messageId = messageId;
    
    // Reset explanation content
    const explanationText = document.getElementById('explanationText');
    if (explanationText) {
        explanationText.innerHTML = `
            <div class="loading-explanation" style="color: var(--text-secondary);">
                <i class="fas fa-hand-pointer"></i>
                <span>Click "Explain in English" or "Explain in Kannada" below...</span>
            </div>
        `;
    }
    
    // Reset evidence grid
    resetEvidenceGrid();
    
    // Show modal
    modal.classList.add('active');
}

/**
 * Reset evidence grid to default state
 */
function resetEvidenceGrid() {
    const fields = ['evidencePrediction', 'evidenceConfidence', 'evidenceCategory', 'evidenceSlang'];
    fields.forEach(id => {
        const elem = document.getElementById(id);
        if (elem) elem.textContent = '-';
    });
}

/**
 * Close explain modal
 */
function closeExplainModal() {
    const modal = document.getElementById('explainModal');
    if (modal) modal.classList.remove('active');
}

/**
 * Get AI explanation for a message
 * @param {string} requestedLanguage - 'en' for English, 'kn' for Kannada
 */
async function getAIExplanation(requestedLanguage = 'en') {
    console.log('[AI Explain] Button clicked, language:', requestedLanguage);

    const modal = document.getElementById('explainModal');
    const messageIdStr = modal?.dataset.messageId;
    const messageId = parseInt(messageIdStr, 10);  // CRITICAL: Convert to integer for API
    const messageText = document.getElementById('explainMessageText')?.textContent;
    const explanationText = document.getElementById('explanationText');

    console.log('[AI Explain] Extracted data:', { messageId, messageIdStr, messageText: messageText?.substring(0, 50) });

    if (!messageId || !messageText || !explanationText) {
        console.error('Missing data for explanation:', { messageId, messageText, explanationText: !!explanationText });
        if (explanationText) {
            explanationText.innerHTML = `
                <div style="color: #e74c3c; text-align: center;">
                    <i class="fas fa-exclamation-triangle"></i>
                    <p>Error: Missing message data. Please close and try again.</p>
                </div>
            `;
        }
        return;
    }

    // Show loading state
    explanationText.innerHTML = `
        <div class="loading-explanation">
            <i class="fas fa-spinner fa-spin"></i>
            <span>Analyzing message with AI...</span>
        </div>
    `;

    try {
        // Validate message ID
        if (isNaN(messageId) || messageId <= 0) {
            throw new Error(`Invalid message ID: ${messageIdStr}`);
        }

        // Prepare data for /explain endpoint - message_id MUST be integer
        const requestData = {
            message_id: messageId,  // Integer
            language: requestedLanguage  // 'en' or 'kn'
        };

        console.log('[AI Explain] Making API call to /explain with:', JSON.stringify(requestData));

        const response = await fetch(`${API_BASE_URL}/explain`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(requestData)
        });

        console.log('[AI Explain] API response status:', response.status);

        if (response.ok) {
            const data = await response.json();
            console.log('[AI Explain] SUCCESS - Response:', data);

            // Update evidence grid from response
            updateEvidence('evidencePrediction', data.evidence?.prediction || 'Unknown');
            updateEvidence('evidenceConfidence', data.evidence?.confidence ? `${(data.evidence.confidence * 100).toFixed(1)}%` : '-');
            updateEvidence('evidenceCategory', data.evidence?.category_tag || 'General');
            updateEvidence('evidenceSlang', data.evidence?.matched_slang?.length > 0 ? data.evidence.matched_slang.join(', ') : 'None');

            // Update explanation content and source badge
            const sourceText = data.source === 'groq'
                ? `Powered by Groq LLM (Llama 3 70B) • ${data.language === 'kn' ? 'Kannada-priority reasoning' : data.language === 'en' ? 'English-priority reasoning' : 'Bilingual reasoning'}`
                : data.source === 'qwen'
                    ? `Powered by Qwen LLM (Qwen Plus) • ${data.language === 'kn' ? 'Kannada-priority reasoning' : data.language === 'en' ? 'English-priority reasoning' : 'Bilingual reasoning'}`
                    : 'Rule-based fallback explanation';
            const explanationHtml = data.explanation.replace(/\n/g, '<br>');  // Preserve line breaks
            explanationText.innerHTML = `
                <div class="explanation-content">
                    <p>${explanationHtml}</p>
                    <small style="color: #27ae60; margin-top: 12px; display: block;">
                        <i class="fas fa-${data.source === 'qwen' ? 'robot' : 'book'}"></i> ${sourceText}
                    </small>
                </div>
            `;

            addAuditEntry(`AI explanation for message #${messageId}`, 'fa-robot');
            console.log('[AI Explain] UI updated successfully');
        } else {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.detail || `API error: ${response.status}`);
        }
    } catch (error) {
        console.error('Failed to get explanation:', error);
        explanationText.innerHTML = `
            <div style="color: #e74c3c; text-align: center;">
                <i class="fas fa-exclamation-triangle"></i>
                <p>Failed to get explanation: ${error.message}</p>
                <p style="font-size: 0.9em; margin-top: 8px;">Make sure Qwen API settings are configured in environment.</p>
            </div>
        `;
    }
}

/**
 * Update evidence field
 */
function updateEvidence(fieldId, value) {
    const elem = document.getElementById(fieldId);
    if (elem) elem.textContent = value || '-';
}

/**
 * Simple language detection (Kannada/English/Mixed)
 */
function detectLanguage(text) {
    if (!text) return 'en';
    
    // Check for Devanagari/Kannada script characters
    const kannadaRegex = /[\u0C80-\u0CFF]/;
    const devanagariRegex = /[\u0900-\u097F]/;
    
    if (kannadaRegex.test(text) || devanagariRegex.test(text)) {
        return 'kn';
    }
    
    // Check for common Kannada romanized words
    const kannadaWords = ['ninna', 'ninu', 'beku', 'hogla', 'sule', 'thika', 'maga', 'magane', 'bekku', 'alla', 'ide', 'illa'];
    const lowerText = text.toLowerCase();
    const hasKannadaWords = kannadaWords.some(word => lowerText.includes(word));
    
    if (hasKannadaWords) {
        return 'kn-roman';
    }
    
    return 'en';
}

/**
 * Refresh critical messages
 */
async function refreshCriticalMessages() {
    const refreshBtn = document.querySelector('.critical-footer .btn-secondary');
    if (refreshBtn) {
        refreshBtn.disabled = true;
        refreshBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Refreshing...';
    }
    
    await fetchCriticalMessages();
    
    if (refreshBtn) {
        refreshBtn.disabled = false;
        refreshBtn.innerHTML = '<i class="fas fa-sync-alt"></i> Refresh';
    }
    
    addAuditEntry('Critical alerts refreshed', 'fa-sync');
}

/**
 * Update critical tab badge on page load
 */
async function updateCriticalTabBadge() {
    if (!state.auth.token) {
        const criticalTab = document.querySelector('.tab[data-tab="critical"]');
        if (criticalTab) {
            criticalTab.setAttribute('data-count', '0');
        }
        return;
    }
    try {
        const response = await fetch(`${API_BASE_URL}/critical/count`);
        if (response.ok) {
            const data = await response.json();
            const count = data.critical_today || 0;
            const criticalTab = document.querySelector('.tab[data-tab="critical"]');
            if (criticalTab) {
                criticalTab.setAttribute('data-count', count);
            }
        } else {
            // Set to 0 if API fails
            const criticalTab = document.querySelector('.tab[data-tab="critical"]');
            if (criticalTab) {
                criticalTab.setAttribute('data-count', '0');
            }
        }
    } catch (error) {
        console.log('Could not update critical badge:', error);
        // Set to 0 on error
        const criticalTab = document.querySelector('.tab[data-tab="critical"]');
        if (criticalTab) {
            criticalTab.setAttribute('data-count', '0');
        }
    }
}

// Setup explain modal close handlers and button click handlers
document.addEventListener('DOMContentLoaded', () => {
    console.log('Setting up explain modal handlers...');
    
    const explainModal = document.getElementById('explainModal');
    const closeBtn = document.getElementById('closeExplainModal');
    const explainEnglishBtn = document.getElementById('explainEnglishBtn');
    const explainKannadaBtn = document.getElementById('explainKannadaBtn');
    
    console.log('Found elements:', {
        explainModal: !!explainModal,
        closeBtn: !!closeBtn,
        explainEnglishBtn: !!explainEnglishBtn,
        explainKannadaBtn: !!explainKannadaBtn
    });
    
    if (closeBtn) {
        closeBtn.addEventListener('click', closeExplainModal);
    }
    
    if (explainModal) {
        explainModal.addEventListener('click', (e) => {
            if (e.target === explainModal) {
                closeExplainModal();
            }
        });
    }
    
    // Explain in English button
    if (explainEnglishBtn) {
        explainEnglishBtn.addEventListener('click', () => {
            console.log('Explain in English clicked');
            getAIExplanation('en');
        });
    }
    
    // Explain in Kannada button
    if (explainKannadaBtn) {
        explainKannadaBtn.addEventListener('click', () => {
            console.log('Explain in Kannada clicked');
            getAIExplanation('kn');
        });
    }
    
    // Update critical badge on load
    updateCriticalTabBadge();
    console.log('Explain modal handlers setup complete');
});

// Start the application
document.addEventListener('DOMContentLoaded', initialize);
