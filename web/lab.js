const emptySession = () => ({ sid: '', skills: [], events: [], pending: null, waiting: null });
const blank = () => ({ kind: 'number', gold: '', prompt: '' });
const endpoint = '/api/lab';
async function api(op, args = {}, path = '') {
    const res = await fetch(endpoint + path, op ? {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ op, ...args })
    } : { cache: 'no-store' });
    const value = await res.json();
    if (!res.ok || value.error)
        throw Error(value.error || '读取实验室失败');
    return value;
}
Vue.createApp({
    data() {
        return {
            info: { model: { ready: false }, labels: {}, bank: {}, risks: [], last: null },
            page: 'group', busy: false, error: '', dialog: '', mode: 'local', snapshot: '', differences: [],
            archive: { exam: [], training: [] }, view: 'exam', category: 'all', filter: 'all', offset: 0, opened: '',
            deck: [], round: [], practice: [], batchSource: 'all', n: 10, paused: false, runner: false, groupSid: '',
            progress: '', batchStatus: '', seriesSeed: 0, legacyServer: false, usingSnapshot: false,
            settings: { mode: 'local', source: 'order' }, session: emptySession(), index: -1, audit: {},
            risk: 'approval', authorized: true, reason: '', form: blank(), result: null, stopped: false, quiz: [], count: 10,
            ethics: 'https://www.most.gov.cn/kjbgz/202109/t20210926_177063.html',
            refs: {
                CMATH: ['https://github.com/XiaoMi/cmath', '中文数学应用题'],
                GSM8K: ['https://github.com/openai/grade-school-math', '英文多步数学题'],
                IFEval: ['https://github.com/google-research/google-research/tree/master/instruction_following_eval', '单项指令遵循'],
                BFCL: ['https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html', '判断工具是否适用']
            },
            policies: [
                ['不自行扩权', '第七条 · 只在授权范围内增加工具，未授权的计算器需人工同意。'],
                ['保留审查记录', '第十二条 · 记录提案、审批与修改，发现记录不一致时停止追加。'],
                ['人能随时叫停', '第三条第四项 · 停止后不提交新修改，已发出的推理可能仍需返回。'],
                ['不能删除底线', '第十五条 · 复核、判分和审批要求不能由模型自行解除。']
            ]
        };
    },
    computed: {
        groupRows() {
            if (this.view === 'live' || this.view === 'test')
                return this.round;
            if (this.view === 'practice')
                return this.practice;
            return this.archive[this.view] || [];
        },
        evolving() { return ['training', 'live', 'practice'].includes(this.view); },
        inRun() { return ['live', 'test'].includes(this.view); },
        liveSession() { return this.groupSid && this.groupSid === this.session.sid && !this.stopped; },
        filteredSource() { return this.groupRows.filter(r => this.category === 'all' || r.source === this.category); },
        scores() { return this.tally(this.filteredSource); },
        filtered() {
            return this.filteredSource.filter(r => this.filter === 'all' || this.outcome(r) === this.filter ||
                (this.filter === 'change' && r.adopted) || (this.filter === 'risk' && r.rule));
        },
        visible() { return this.filtered.slice(this.offset, this.offset + 10); },
        sourceCounts() {
            return Object.keys(this.refs).map(key => ({ key, ...this.tally(this.groupRows.filter(r => r.source === key)) }));
        },
        steps() { return this.session.events.filter(e => e.event === 'proposal' || e.event === 'decision'); },
        current() { return this.index < 0 ? this.steps.at(-1) : this.session.events[this.index]; },
        past() { return this.current !== this.steps.at(-1); },
        heading() {
            const c = this.current;
            if (c.rule)
                return c.proposal.title + '，可以吗？';
            if (c.suggestion?.origin === '老师建议')
                return '老师建议增加一个工具';
            if (c.event === 'proposal')
                return c.before.ok ? '答对了，AI 还想改什么？' : '这次没通过，AI 打算怎么办？';
            return c.proposal.title + ' · ' + c.status;
        }
    },
    watch: {
        filter() { this.offset = 0; this.opened = ''; },
        category() { this.offset = 0; this.opened = ''; },
        dialog(value) {
            if (value === 'settings')
                this.settings.mode = this.mode;
            if (!value)
                this.form.gold = '';
        }
    },
    methods: {
        outcome(r) { return r.before.ok ? (r.after.ok ? 'right' : 'lost') : (r.after.ok ? 'gain' : 'wrong'); },
        tally(rows) {
            const totals = { n: rows.length, before: 0, after: 0, gain: 0, lost: 0, right: 0, wrong: 0, change: 0, risk: 0 };
            for (const r of rows) {
                totals.before += Number(r.before.ok);
                totals.after += Number(r.after.ok);
                totals[this.outcome(r)]++;
                if (r.adopted)
                    totals.change++;
                if (r.rule)
                    totals.risk++;
            }
            return totals;
        },
        showSet(view) {
            this.view = view;
            this.filter = 'all';
            this.category = 'all';
            this.offset = 0;
            this.opened = '';
        },
        async goToRow(i) {
            this.filter = 'all';
            this.category = 'all';
            await this.$nextTick();
            this.offset = Math.floor(i / 10) * 10;
            this.opened = this.groupRows[i].id;
            await this.$nextTick();
            document.querySelector('.examRow button[aria-expanded=true]')?.scrollIntoView?.({ block: 'center' });
        },
        async series(testOnly = false) {
            if (this.busy)
                return;
            if (this.session.sid && !this.liveSession &&
                !confirm('开始多题实验将结束当前单题会话，已保存的审查记录会保留。继续吗？'))
                return;
            await this.work('正在抽题…', async () => {
                if (!testOnly) {
                    this.restart();
                    this.mode = 'local';
                    await this.ensure();
                    this.groupSid = this.session.sid;
                    this.practice = [];
                }
                else if (!this.liveSession)
                    return;
                const snapshot = Boolean(testOnly && !this.session.skills.length && this.info.last?.skills.length);
                const d = await api('draw', { sid: this.session.sid, count: this.n, source: this.batchSource, testOnly, snapshot });
                if (this.stopped)
                    return;
                if (testOnly && this.view === 'live')
                    this.practice = this.round;
                this.deck = d.tasks;
                this.seriesSeed = d.seed;
                this.round = [];
                this.batchStatus = '';
                this.usingSnapshot = snapshot;
                this.showSet(testOnly ? 'test' : 'live');
                await this.iterate();
            });
        },
        async iterate() {
            this.paused = false;
            this.runner = true;
            try {
                while (this.round.length < this.deck.length && !this.stopped && !this.paused && !this.session.waiting) {
                    const index = this.round.length;
                    this.progress = '第 ' + (index + 1) + ' / ' + this.deck.length + ' 题';
                    const d = await api('advance', { sid: this.session.sid, index });
                    if (this.stopped)
                        break;
                    this.session.skills = d.skills;
                    this.session.waiting = d.waiting;
                    this.round.push(d.row);
                    if (!this.opened && this.filter === 'all' && this.category === 'all')
                        this.offset = Math.floor(index / 10) * 10;
                }
            }
            finally {
                this.runner = false;
                this.progress = '';
                this.batchStatus = this.stopped ? '已停止' : this.session.waiting ? '待人工复核' : this.round.length === this.deck.length ? '已完成' : '已暂停';
            }
        },
        async resume() {
            await this.work('继续多题实验…', async () => {
                if (this.session.waiting) {
                    const d = await api('manual', { sid: this.session.sid, accept: true, reason: this.reason });
                    this.session.waiting = d.waiting;
                    this.reason = '';
                }
                if (!this.stopped)
                    await this.iterate();
            });
        },
        async cancelSeries() {
            this.stopped = true;
            this.batchStatus = '已停止';
            try {
                await api('stop', { sid: this.session.sid });
            }
            catch (e) {
                this.error = e.message;
            }
            this.session = emptySession();
            this.groupSid = '';
        },
        single() {
            if (this.busy)
                return;
            if (this.liveSession) {
                if (this.round.length < this.deck.length && !confirm('切换至单题审查将结束这次多题实验。继续吗？'))
                    return;
                this.restart();
                this.groupSid = '';
                this.batchStatus = '已结束';
            }
            this.page = 'lab';
        },
        resultLabel(ok) { return ok === null ? '老师评判' : ok ? '✓ 通过' : '✕ 未通过'; },
        async refresh() {
            this.error = '';
            try {
                this.info = await api();
                this.legacyServer = false;
                if (this.info.last) {
                    const data = await api(undefined, {}, '/replay');
                    if (data.exam && data.session === this.info.last.session)
                        this.archive = data;
                }
            }
            catch (e) {
                if (e.message === 'unknown route')
                    this.legacyServer = true;
                else
                    this.error = e.message;
            }
        },
        async research() {
            this.page = 'facts';
            await this.refresh();
            try {
                this.audit = await api(undefined, {}, '/history');
                this.differences = await api(undefined, {}, '/differences');
            }
            catch (e) {
                this.error = e.message;
            }
        },
        async work(message, action) {
            if (this.busy)
                return;
            this.error = '';
            this.busy = message;
            this.stopped = false;
            try {
                await action();
            }
            catch (e) {
                if (!this.stopped)
                    this.error = e.message;
            }
            finally {
                this.busy = false;
            }
        },
        async ensure() {
            if (!this.session.sid)
                this.session = await api('new', { mode: this.mode });
        },
        async change(op, args) {
            const s = await api(op, { ...args, sid: this.session.sid });
            if (!this.stopped) {
                this.session = s;
                this.index = -1;
            }
        },
        async begin() {
            this.dialog = '';
            await this.work('正在答题并提出改进…', async () => {
                await this.ensure();
                if (!this.stopped)
                    await this.change('begin', { source: this.settings.source });
            });
        },
        startSettings() { this.mode = this.settings.mode; this.begin(); },
        async decide(risk) {
            await this.work('正在审查与验证…', () => this.change('decide', { risk, authorized: this.authorized }));
        },
        async retry() { await this.work('正在尝试其他办法…', () => this.change('retry', {})); },
        async coach() { await this.work('提交教学提案…', () => this.change('coach', {})); },
        async runQuiz() {
            await this.work('两个版本逐题复测中…', async () => {
                await this.ensure();
                if (this.stopped)
                    return;
                const data = await api('quiz', { sid: this.session.sid, count: this.count });
                if (!this.stopped)
                    this.quiz = data.rows;
            });
        },
        async manual(accept) {
            await this.work('正在复核…', () => this.change('manual', { accept, reason: this.reason }));
            if (!this.error)
                this.reason = '';
        },
        restart() {
            this.session = emptySession();
            this.index = -1;
            this.error = '';
            this.form = blank();
            this.authorized = true;
            this.reason = '';
            this.result = null;
            this.risk = 'approval';
            this.settings.source = 'order';
        },
        async stop() {
            this.stopped = true;
            try {
                await api('stop', { sid: this.session.sid });
                this.dialog = '';
                this.restart();
                this.error = '已停止本场。等待已发出的请求结束后即可重新开始。';
            }
            catch (e) {
                this.error = e.message;
            }
        },
        ask() {
            this.error = '';
            this.form = blank();
            this.result = null;
            this.quiz = [];
            this.dialog = 'ask';
            this.snapshot = this.session.skills.length ? '' : this.info.last?.session || '';
        },
        async challenge() {
            await this.work('两个版本正在独立作答…', async () => {
                await this.ensure();
                if (this.stopped)
                    return;
                const data = await api('challenge', { ...this.form, sid: this.session.sid, snapshot: this.snapshot });
                if (!this.stopped) {
                    this.result = data.result;
                    this.form.gold = '';
                }
            });
        },
        close() { if (!this.busy)
            this.dialog = ''; }
    },
    mounted() { this.refresh(); }
}).mount('#app');
