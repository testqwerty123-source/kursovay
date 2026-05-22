"""
Інтерактивне моделювання поширення кібератаки у корпоративній мережі.

Програма реалізує:
  * генерацію графа корпоративної мережі (NetworkX);
  * власні реалізації BFS, DFS, Дейкстри;
  * дискретну SIR-модель поширення зараження;
  * аналіз критичних вузлів (точки зчленування, мости, центральність);
  * інтерактивний веб-інтерфейс на Streamlit.

Запуск:
    streamlit run cyberattack_simulator.py
    python cyberattack_simulator.py        # консольний демо-режим

Використовувані бібліотеки: streamlit, networkx, matplotlib, numpy, pandas.
"""

from __future__ import annotations

import heapq
import io
import math
import random
import sys
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


# ============================================================
# КОНСТАНТИ ТА КОНФІГУРАЦІЯ
# ============================================================

# Кольорова палітра для типів вузлів (Tableau 10).
TYPE_COLOR: Dict[str, str] = {
    'firewall':    '#7f0000',
    'router':      '#1f77b4',
    'switch':      '#ff7f0e',
    'server':      '#2ca02c',
    'workstation': '#9467bd',
}

# Базова вразливість для типу вузла (від 0 до 1).
# Чим більше значення, тим легше зловмиснику закріпитися.
TYPE_VULNERABILITY: Dict[str, float] = {
    'firewall':    0.05,
    'router':      0.20,
    'switch':      0.30,
    'server':      0.45,
    'workstation': 0.65,
}

# Стани вузлів у моделі SIR з ізоляцією.
SAFE = 0       # Susceptible — потенційно вразливий, але не уражений.
INFECTED = 1   # Infected    — вузол скомпрометовано.
RECOVERED = 2  # Recovered   — відновлено, патч застосовано.
ISOLATED = 3   # Isolated    — виявлено та відключено від мережі.

STATE_NAME: Dict[int, str] = {
    SAFE: 'захищений',
    INFECTED: 'заражений',
    RECOVERED: 'відновлений',
    ISOLATED: 'ізольований',
}

STATE_COLOR: Dict[int, str] = {
    SAFE: '#2ca02c',
    INFECTED: '#d62728',
    RECOVERED: '#1f77b4',
    ISOLATED: '#7f7f7f',
}


# ============================================================
# 1. ПОБУДОВА КОРПОРАТИВНОЇ МЕРЕЖІ
# ============================================================

def create_corporate_network(seed: int = 42) -> nx.Graph:
    """Будує детермінований граф типової корпоративної мережі.

    Топологія включає периметровий міжмережевий екран, два магістральних
    маршрутизатори, чотири комутатори підрозділів, чотири сервери та
    десять робочих станцій. Кожному ребру призначено пропускну здатність
    у Мбіт/с і вагу w = 1000 / bandwidth.
    """
    random.seed(seed)
    g = nx.Graph()

    g.add_node('FW',  type='firewall')
    g.add_node('R1',  type='router')
    g.add_node('R2',  type='router')

    for sw in ('SW_FIN', 'SW_IT', 'SW_SEC', 'SW_HR'):
        g.add_node(sw, type='switch')

    for srv in ('SRV_DB', 'SRV_WEB', 'SRV_MAIL', 'SRV_FILE'):
        g.add_node(srv, type='server')

    for i in range(1, 11):
        g.add_node(f'PC{i:02d}', type='workstation')

    backbone: List[Tuple[str, str, int]] = [
        ('FW',  'R1', 1000),
        ('FW',  'R2', 1000),
        ('R1',  'R2', 1000),
        ('R1',  'SW_FIN', 500),
        ('R1',  'SW_IT',  500),
        ('R2',  'SW_SEC', 500),
        ('R2',  'SW_HR',  500),
        ('R1',  'SRV_DB',   1000),
        ('R2',  'SRV_WEB',  1000),
        ('R1',  'SRV_MAIL',  500),
        ('R2',  'SRV_FILE',  500),
        ('SW_IT', 'SRV_DB',  500),
        ('SW_IT', 'SRV_WEB', 500),
    ]

    workstation_links: Dict[str, List[str]] = {
        'SW_FIN': ['PC01', 'PC02'],
        'SW_IT':  ['PC03', 'PC04', 'PC05'],
        'SW_SEC': ['PC06', 'PC07'],
        'SW_HR':  ['PC08', 'PC09', 'PC10'],
    }

    for u, v, bw in backbone:
        g.add_edge(u, v, bandwidth=bw, weight=1000.0 / bw)

    for sw, pcs in workstation_links.items():
        for pc in pcs:
            g.add_edge(sw, pc, bandwidth=100, weight=1000.0 / 100)

    return g


# ============================================================
# 2. ВЛАСНІ РЕАЛІЗАЦІЇ ОБХОДУ ГРАФА
# ============================================================

def bfs(graph: nx.Graph, source: str) -> List[str]:
    """Обхід у ширину (BFS). Повертає список вузлів у порядку відвідування."""
    if source not in graph:
        return []
    visited: Set[str] = {source}
    order: List[str] = []
    queue: deque = deque([source])
    while queue:
        u = queue.popleft()
        order.append(u)
        for v in sorted(graph.neighbors(u)):
            if v not in visited:
                visited.add(v)
                queue.append(v)
    return order


def dfs(graph: nx.Graph, source: str) -> List[str]:
    """Обхід у глибину (DFS), ітеративна реалізація через стек."""
    if source not in graph:
        return []
    visited: Set[str] = set()
    order: List[str] = []
    stack: List[str] = [source]
    while stack:
        u = stack.pop()
        if u in visited:
            continue
        visited.add(u)
        order.append(u)
        for v in sorted(graph.neighbors(u), reverse=True):
            if v not in visited:
                stack.append(v)
    return order


def dijkstra(graph: nx.Graph, source: str) -> Tuple[Dict[str, float], Dict[str, Optional[str]]]:
    """Алгоритм Дейкстри з мін-купою (heapq).

    Повертає словник найкоротших відстаней та словник попередників
    для реконструкції шляху.
    """
    dist: Dict[str, float] = {n: math.inf for n in graph.nodes()}
    prev: Dict[str, Optional[str]] = {n: None for n in graph.nodes()}
    dist[source] = 0.0
    pq: List[Tuple[float, str]] = [(0.0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v in graph.neighbors(u):
            w = graph[u][v]['weight']
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, prev


def reconstruct_path(prev: Dict[str, Optional[str]], target: str) -> List[str]:
    """Відновлення шляху з результатів Дейкстри."""
    path: List[str] = []
    u: Optional[str] = target
    while u is not None:
        path.append(u)
        u = prev[u]
    return list(reversed(path))


# ============================================================
# 3. SIR-МОДЕЛЬ ПОШИРЕННЯ КІБЕРАТАКИ
# ============================================================

@dataclass
class SimulationParams:
    """Параметри однієї симуляції атаки.

    infection_prob   — базова ймовірність зараження сусіда за крок (β).
    recovery_prob    — ймовірність відновлення за крок (γ).
    detection_prob   — ймовірність виявлення SIEM/IDS і ізоляції вузла.
    use_vulnerability — чи враховувати тип вузла при оцінці ризику.
    max_steps        — горизонт моделювання (кроків часу).
    seed             — насіння PRNG.
    """
    infection_prob: float = 0.30
    recovery_prob: float = 0.10
    detection_prob: float = 0.05
    use_vulnerability: bool = True
    max_steps: int = 50
    seed: int = 42


def simulate_sir(
    graph: nx.Graph,
    source: str,
    params: SimulationParams,
) -> Tuple[pd.DataFrame, Dict[str, int], Dict[int, Dict[str, int]]]:
    """Моделює дискретну SIR-динаміку на графі мережі.

    Алгоритм одного кроку:
      1. Для кожного зараженого вузла переглядаємо сусідів. Якщо сусід
         перебуває у стані SAFE, він заражається з імовірністю
         p = β * (vuln(type) / vuln_max).
      2. Заражений вузол з імовірністю detection_prob ізолюється.
      3. Інакше — з імовірністю recovery_prob переходить у RECOVERED.

    Симуляція зупиняється або після max_steps, або коли заражених
    вузлів у мережі не залишилось.
    """
    rng = random.Random(params.seed)
    state: Dict[str, int] = {n: SAFE for n in graph.nodes()}
    state[source] = INFECTED
    history_rows: List[Dict[str, int]] = []
    snapshots: Dict[int, Dict[str, int]] = {}
    vuln_max = max(TYPE_VULNERABILITY.values())

    def record(step: int) -> None:
        counts = {SAFE: 0, INFECTED: 0, RECOVERED: 0, ISOLATED: 0}
        for s in state.values():
            counts[s] += 1
        history_rows.append({
            'step':       step,
            'safe':       counts[SAFE],
            'infected':   counts[INFECTED],
            'recovered':  counts[RECOVERED],
            'isolated':   counts[ISOLATED],
        })
        snapshots[step] = dict(state)

    record(0)

    for step in range(1, params.max_steps + 1):
        new_state = dict(state)

        for u in graph.nodes():
            if state[u] != INFECTED:
                continue

            for v in graph.neighbors(u):
                if state[v] != SAFE or new_state[v] != SAFE:
                    continue
                p = params.infection_prob
                if params.use_vulnerability:
                    v_type = graph.nodes[v].get('type', 'workstation')
                    p *= TYPE_VULNERABILITY[v_type] / vuln_max
                if rng.random() < p:
                    new_state[v] = INFECTED

            if rng.random() < params.detection_prob:
                new_state[u] = ISOLATED
                continue

            if rng.random() < params.recovery_prob:
                new_state[u] = RECOVERED

        state = new_state
        record(step)

        if not any(s == INFECTED for s in state.values()):
            break

    df = pd.DataFrame(history_rows)
    return df, state, snapshots


# ============================================================
# 4. АНАЛІЗ КРИТИЧНОСТІ ВУЗЛІВ
# ============================================================

def find_articulation_points(graph: nx.Graph) -> List[str]:
    """Точки зчленування. Видалення такої вершини збільшує кількість компонент."""
    return sorted(nx.articulation_points(graph))


def find_bridges(graph: nx.Graph) -> List[Tuple[str, str]]:
    """Мости — ребра, видалення яких роз'єднує граф."""
    return [tuple(sorted(e)) for e in nx.bridges(graph)]


def betweenness_centrality(graph: nx.Graph) -> Dict[str, float]:
    """Посередницька центральність з урахуванням ваги ребер."""
    return nx.betweenness_centrality(graph, weight='weight')


def degree_centrality(graph: nx.Graph) -> Dict[str, float]:
    """Ступенева центральність."""
    return nx.degree_centrality(graph)


def attack_priority(graph: nx.Graph) -> pd.DataFrame:
    """Зведена таблиця критичності вузлів для пріоритизації захисту."""
    bc = betweenness_centrality(graph)
    dc = degree_centrality(graph)
    aps = set(find_articulation_points(graph))
    rows: List[Dict] = []
    for n in graph.nodes():
        t = graph.nodes[n]['type']
        rows.append({
            'node':                 n,
            'type':                 t,
            'degree':               graph.degree(n),
            'degree_centrality':    round(dc[n], 4),
            'betweenness':          round(bc[n], 4),
            'is_articulation':      n in aps,
            'vulnerability':        TYPE_VULNERABILITY[t],
        })
    df = pd.DataFrame(rows)
    df['risk_score'] = (
        df['betweenness'] * 0.5
        + df['degree_centrality'] * 0.3
        + df['vulnerability'] * 0.2
    )
    df = df.sort_values('risk_score', ascending=False).reset_index(drop=True)
    return df


# ============================================================
# 5. ВІЗУАЛІЗАЦІЯ
# ============================================================

def compute_layout(graph: nx.Graph, seed: int = 42) -> Dict[str, Tuple[float, float]]:
    return nx.spring_layout(graph, seed=seed, k=0.85, iterations=100)


def draw_network(
    graph: nx.Graph,
    state: Optional[Dict[str, int]] = None,
    source: Optional[str] = None,
    pos: Optional[Dict[str, Tuple[float, float]]] = None,
    title: str = 'Корпоративна мережа',
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11.0, 7.0))
    if pos is None:
        pos = compute_layout(graph)

    if state is None:
        node_colors = [TYPE_COLOR[graph.nodes[n]['type']] for n in graph.nodes()]
    else:
        node_colors = [STATE_COLOR[state[n]] for n in graph.nodes()]

    sizes_by_type = {'firewall': 950, 'router': 800, 'switch': 600, 'server': 700, 'workstation': 380}
    node_sizes = [sizes_by_type[graph.nodes[n]['type']] for n in graph.nodes()]

    nx.draw_networkx_edges(graph, pos, ax=ax, alpha=0.45, width=1.2)
    nx.draw_networkx_nodes(
        graph, pos, ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors='black', linewidths=1.2,
    )
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=8)

    if source is not None and source in graph:
        nx.draw_networkx_nodes(
            graph, pos, nodelist=[source], ax=ax,
            node_color='none', edgecolors='red',
            linewidths=3.0, node_size=1100,
        )

    ax.set_axis_off()
    ax.set_title(title)
    fig.tight_layout()
    return fig


def draw_dynamics(history: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10.0, 5.0))
    ax.plot(history['step'], history['safe'],      'g-', label='Захищені',    linewidth=2.0)
    ax.plot(history['step'], history['infected'],  'r-', label='Заражені',    linewidth=2.0)
    ax.plot(history['step'], history['recovered'], 'b-', label='Відновлені',  linewidth=2.0)
    ax.plot(history['step'], history['isolated'],  color='#7f7f7f', label='Ізольовані', linewidth=2.0)
    ax.set_xlabel('Крок часу t')
    ax.set_ylabel('Кількість вузлів')
    ax.set_title('Динаміка SIR-моделі поширення кібератаки')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()


# ============================================================
# 6. ОБРОБКА АГРЕГОВАНИХ РЕЗУЛЬТАТІВ
# ============================================================

def summarise(history: pd.DataFrame, state: Dict[str, int]) -> Dict[str, float]:
    """Зведені метрики атаки."""
    total = len(state)
    last = history.iloc[-1]
    ever_infected = total - int(last['safe'])
    peak_infected = int(history['infected'].max())
    peak_step = int(history.loc[history['infected'].idxmax(), 'step'])
    return {
        'duration_steps':     int(last['step']),
        'ever_infected':      int(ever_infected),
        'ever_infected_pct':  round(100 * ever_infected / total, 1),
        'peak_infected':      peak_infected,
        'peak_step':          peak_step,
        'recovered':          int(last['recovered']),
        'isolated':           int(last['isolated']),
        'safe_at_end':        int(last['safe']),
    }


def save_history_csv(history: pd.DataFrame, path: str) -> None:
    history.to_csv(path, index=False, encoding='utf-8')


# ============================================================
# 7. ІНТЕРФЕЙС STREAMLIT
# ============================================================

def run_streamlit() -> None:
    """Точка входу Streamlit-додатку."""
    import streamlit as st

    st.set_page_config(
        page_title='Симулятор кібератак',
        page_icon='🛡️',
        layout='wide',
    )

    st.title('Інтерактивне моделювання поширення кібератаки')
    st.caption('Курсова робота з дисципліни «Алгоритмізація та програмування»')

    graph = create_corporate_network()
    pos = compute_layout(graph)

    with st.sidebar:
        st.header('Параметри атаки')
        source = st.selectbox(
            'Початкова точка зараження',
            options=sorted(graph.nodes()),
            index=sorted(graph.nodes()).index('PC03'),
        )
        infection_prob = st.slider('β — ймовірність зараження сусіда', 0.0, 1.0, 0.30, 0.01)
        recovery_prob  = st.slider('γ — ймовірність відновлення',     0.0, 1.0, 0.10, 0.01)
        detection_prob = st.slider('δ — ймовірність виявлення',       0.0, 1.0, 0.05, 0.01)
        use_vuln       = st.checkbox('Враховувати вразливість типу вузла', value=True)
        max_steps      = st.slider('Максимум кроків', 5, 200, 50, 1)
        seed           = st.number_input('Насіння PRNG', value=42, step=1)
        runs           = st.slider('Кількість прогонів (Monte Carlo)', 1, 100, 1, 1)
        run_btn        = st.button('🚀 Запустити симуляцію', type='primary')

    tab_net, tab_sim, tab_metrics, tab_paths, tab_about = st.tabs([
        '🌐 Мережа',
        '🦠 Симуляція',
        '📊 Аналітика',
        '🛣️ Шляхи атаки',
        'ℹ️ Про роботу',
    ])

    with tab_net:
        st.subheader('Топологія корпоративної мережі')
        col1, col2 = st.columns([3, 1])
        with col1:
            fig = draw_network(graph, source=source, pos=pos,
                               title='Граф корпоративної мережі')
            st.pyplot(fig)
        with col2:
            st.metric('Вузлів',     graph.number_of_nodes())
            st.metric('Ребер',      graph.number_of_edges())
            st.metric('Звʼязний', 'так' if nx.is_connected(graph) else 'ні')
            density = nx.density(graph)
            st.metric('Щільність',  f'{density:.4f}')
            try:
                diameter = nx.diameter(graph)
            except nx.NetworkXError:
                diameter = '—'
            st.metric('Діаметр',    diameter)

        st.subheader('Список вузлів')
        nodes_df = pd.DataFrame([
            {'node': n, 'type': graph.nodes[n]['type'],
             'degree': graph.degree(n)}
            for n in sorted(graph.nodes())
        ])
        st.dataframe(nodes_df, use_container_width=True, hide_index=True)

    with tab_sim:
        st.subheader('SIR-модель поширення кібератаки')
        params = SimulationParams(
            infection_prob=infection_prob,
            recovery_prob=recovery_prob,
            detection_prob=detection_prob,
            use_vulnerability=use_vuln,
            max_steps=max_steps,
            seed=int(seed),
        )

        if run_btn or 'last_history' not in st.session_state:
            with st.spinner('Виконується моделювання...'):
                if runs == 1:
                    history, final_state, snapshots = simulate_sir(graph, source, params)
                    st.session_state['last_history']   = history
                    st.session_state['last_state']     = final_state
                    st.session_state['last_snapshots'] = snapshots
                    st.session_state['last_runs']      = None
                else:
                    all_runs: List[pd.DataFrame] = []
                    for r in range(runs):
                        p = SimulationParams(
                            infection_prob=infection_prob,
                            recovery_prob=recovery_prob,
                            detection_prob=detection_prob,
                            use_vulnerability=use_vuln,
                            max_steps=max_steps,
                            seed=int(seed) + r,
                        )
                        h, _, _ = simulate_sir(graph, source, p)
                        h['run'] = r
                        all_runs.append(h)
                    st.session_state['last_runs'] = pd.concat(all_runs, ignore_index=True)
                    history, final_state, snapshots = simulate_sir(graph, source, params)
                    st.session_state['last_history']   = history
                    st.session_state['last_state']     = final_state
                    st.session_state['last_snapshots'] = snapshots

        history   = st.session_state['last_history']
        state     = st.session_state['last_state']
        snapshots = st.session_state['last_snapshots']

        col_a, col_b = st.columns(2)
        with col_a:
            fig_dyn = draw_dynamics(history)
            st.pyplot(fig_dyn)

        with col_b:
            step_view = st.slider('Перегляд кроку', 0, max(snapshots.keys()), 0)
            fig_state = draw_network(
                graph,
                state=snapshots[step_view],
                source=source, pos=pos,
                title=f'Стан на кроці t = {step_view}',
            )
            st.pyplot(fig_state)

        st.subheader('Підсумкові метрики атаки')
        m = summarise(history, state)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Тривалість, кроків', m['duration_steps'])
        c2.metric('Уражено вузлів',     f'{m["ever_infected"]} ({m["ever_infected_pct"]}%)')
        c3.metric('Пік заражених',      f'{m["peak_infected"]} (t = {m["peak_step"]})')
        c4.metric('Ізольовано',         m['isolated'])

        st.subheader('Журнал моделювання')
        st.dataframe(history, use_container_width=True, hide_index=True)

        csv = history.to_csv(index=False).encode('utf-8')
        st.download_button(
            '⬇️ Завантажити CSV журналу',
            data=csv,
            file_name='attack_history.csv',
            mime='text/csv',
        )

        if st.session_state.get('last_runs') is not None:
            st.subheader('Monte Carlo: усереднення по прогонах')
            mc = st.session_state['last_runs']
            mc_avg = mc.groupby('step')[['safe', 'infected', 'recovered', 'isolated']].mean()
            st.line_chart(mc_avg)

    with tab_metrics:
        st.subheader('Критичні вузли мережі')
        priority = attack_priority(graph)
        st.dataframe(priority, use_container_width=True, hide_index=True)

        st.subheader('Точки зчленування та мости')
        col_x, col_y = st.columns(2)
        with col_x:
            aps = find_articulation_points(graph)
            st.write('**Точки зчленування:**', ', '.join(aps) if aps else 'немає')
        with col_y:
            br = find_bridges(graph)
            st.write('**Мости:**')
            for u, v in br:
                st.write(f'  • {u} — {v}')

        st.subheader('Розподіл за типами')
        types_df = pd.DataFrame([
            {'type': t,
             'count': sum(1 for n in graph.nodes() if graph.nodes[n]['type'] == t),
             'vulnerability': TYPE_VULNERABILITY[t]}
            for t in TYPE_COLOR
        ])
        st.bar_chart(types_df.set_index('type')['count'])

    with tab_paths:
        st.subheader('Найкоротший шлях зловмисника (алгоритм Дейкстри)')
        col_s, col_t = st.columns(2)
        with col_s:
            attacker_src = st.selectbox(
                'Джерело атаки',
                options=sorted(graph.nodes()),
                index=sorted(graph.nodes()).index('FW'),
                key='atk_src',
            )
        with col_t:
            attacker_dst = st.selectbox(
                'Ціль',
                options=sorted(graph.nodes()),
                index=sorted(graph.nodes()).index('SRV_DB'),
                key='atk_dst',
            )

        dist, prev = dijkstra(graph, attacker_src)
        path = reconstruct_path(prev, attacker_dst)
        if dist[attacker_dst] == math.inf:
            st.warning('Шлях не існує.')
        else:
            st.success(' → '.join(path))
            st.write(f'**Сумарна вага:** {dist[attacker_dst]:.3f}')
            st.write(f'**Кількість стрибків:** {len(path) - 1}')

        st.subheader('BFS-обхід (поширення «без обмежень»)')
        bfs_order = bfs(graph, attacker_src)
        st.code(' → '.join(bfs_order), language='text')

        st.subheader('DFS-обхід')
        dfs_order = dfs(graph, attacker_src)
        st.code(' → '.join(dfs_order), language='text')

    with tab_about:
        st.markdown(
            """
            ## Про програму

            Інтерактивний симулятор побудовано на базі моделі **SIR**
            (Susceptible–Infected–Recovered) з додатковим станом
            *Isolated* для імітації роботи систем виявлення вторгнень.

            ### Ключові алгоритми
            - **BFS** — пошук у ширину для побудови дерева поширення.
            - **DFS** — пошук у глибину для аналізу досяжності.
            - **Дейкстра** — найкоротші шляхи зі зваженою матрицею.
            - **Тарʼян** — точки зчленування та мости.
            - **SIR-симуляція** — дискретна стохастична динаміка.

            ### Технологічний стек
            - Python 3.10+
            - NetworkX, Matplotlib, NumPy, Pandas
            - Streamlit для інтерактивного веб-інтерфейсу
            """
        )


# ============================================================
# 8. КОНСОЛЬНИЙ ДЕМО-РЕЖИМ
# ============================================================

def run_console_demo() -> None:
    """Запуск без Streamlit. Виводить ключові метрики у stdout."""
    print('=' * 72)
    print(' СИМУЛЯТОР ПОШИРЕННЯ КІБЕРАТАКИ — КОНСОЛЬНИЙ РЕЖИМ ')
    print('=' * 72)

    g = create_corporate_network()
    print(f'\nМережа: {g.number_of_nodes()} вузлів, {g.number_of_edges()} ребер.')
    print(f'Звʼязність: {nx.is_connected(g)}')

    print('\n--- Точки зчленування ---')
    print(', '.join(find_articulation_points(g)))

    print('\n--- Мости ---')
    for u, v in find_bridges(g):
        print(f'  {u} — {v}')

    print('\n--- Найкоротший шлях FW → SRV_DB (Дейкстра) ---')
    dist, prev = dijkstra(g, 'FW')
    print(' -> '.join(reconstruct_path(prev, 'SRV_DB')))
    print(f'Вага шляху: {dist["SRV_DB"]:.3f}')

    print('\n--- BFS від PC03 ---')
    print(' -> '.join(bfs(g, 'PC03')))

    print('\n--- SIR-симуляція ---')
    params = SimulationParams(
        infection_prob=0.35,
        recovery_prob=0.10,
        detection_prob=0.05,
        max_steps=50,
        seed=42,
    )
    history, state, _ = simulate_sir(g, 'PC03', params)
    summary = summarise(history, state)
    print(history.to_string(index=False))
    print('\nПідсумок:')
    for k, val in summary.items():
        print(f'  {k:20s} = {val}')

    save_history_csv(history, 'attack_history.csv')
    fig = draw_dynamics(history)
    fig.savefig('attack_dynamics.png', dpi=130, bbox_inches='tight')
    plt.close(fig)
    fig2 = draw_network(g, state=state, source='PC03',
                        title='Стан мережі після атаки')
    fig2.savefig('attack_network.png', dpi=130, bbox_inches='tight')
    plt.close(fig2)
    print('\nЗбережено: attack_history.csv, attack_dynamics.png, attack_network.png')


def main() -> None:
    """Головна функція з обробкою винятків."""
    try:
        if 'streamlit' in sys.modules or any('streamlit' in a for a in sys.argv):
            run_streamlit()
        else:
            run_console_demo()
    except KeyboardInterrupt:
        print('\nПерервано користувачем.')
    except Exception as exc:
        print(f'Виникла помилка: {exc!r}')
        raise


if __name__ == '__main__':
    main()
