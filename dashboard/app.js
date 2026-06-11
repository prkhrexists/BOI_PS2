// ==========================================
// MOCK DATA GENERATION
// ==========================================
function generateAccounts() {
    const occupations = ['Student', 'Self-Employed', 'Salaried', 'Housewife', 'Agriculture'];
    const geos = ['Urban', 'Semi-Urban', 'Rural', 'Metro'];
    
    let accounts = [];
    for(let i=0; i<50; i++) {
        // High MRI scores at top, descending
        const mri = (0.95 - (i * 0.01) + (Math.random() * 0.05)).toFixed(3);
        const risk = mri > 0.8 ? 'High' : (mri > 0.6 ? 'Medium' : 'Low');
        
        const velocity = (Math.random() * 1500 + 500).toFixed(0);
        const twinDist = (Math.random() * 0.5 + 0.1).toFixed(2);
        
        accounts.push({
            id: 'ACC-' + Math.floor(100000 + Math.random() * 900000),
            mri: parseFloat(mri),
            risk: risk,
            velocity: velocity,
            twinDist: twinDist,
            // Subscores 0 to 100%
            score_vel: Math.floor(Math.random() * 40 + 60), 
            score_if: Math.floor(Math.random() * 30 + 70),
            score_vae: Math.floor(Math.random() * 50 + 50),
            // Details
            mule_bal: '$' + (Math.random() * 5000 + 100).toFixed(2),
            twin_bal: '$' + (Math.random() * 5000 + 100).toFixed(2),
            mule_vel: (Math.random() * 5 + 1).toFixed(1) + ' tx/day',
            twin_vel: (Math.random() * 2 + 0.1).toFixed(1) + ' tx/day',
            occ: occupations[Math.floor(Math.random()*occupations.length)]
        });
    }
    return accounts;
}

const ACCOUNTS = generateAccounts();

// ==========================================
// UI LOGIC & NAVIGATION
// ==========================================
document.addEventListener('DOMContentLoaded', () => {
    
    // Sidebar Navigation
    const navItems = document.querySelectorAll('.nav-item');
    const views = document.querySelectorAll('.view-section');

    navItems.forEach(item => {
        item.addEventListener('click', () => {
            // Update active nav
            navItems.forEach(n => n.classList.remove('active'));
            item.classList.add('active');
            
            // Switch view
            const targetId = item.getAttribute('data-view');
            views.forEach(v => {
                if(v.id === targetId) {
                    v.classList.add('active');
                } else {
                    v.classList.remove('active');
                }
            });
            
            // Re-render heatmap if operations view
            if(targetId === 'operations-view') {
                setTimeout(renderHeatmap, 100);
            }
        });
    });

    // Populate Table
    const tbody = document.getElementById('accounts-tbody');
    ACCOUNTS.forEach(acc => {
        const tr = document.createElement('tr');
        tr.className = 'clickable-row';
        tr.innerHTML = `
            <td style="font-family: monospace; font-weight: 600; color: var(--color-legit)">${acc.id}</td>
            <td style="font-weight: 700; color: ${acc.mri > 0.8 ? 'var(--color-mule)' : 'var(--color-warning)'}">${acc.mri}</td>
            <td><span class="badge ${acc.risk.toLowerCase()}">${acc.risk}</span></td>
            <td>${acc.velocity} tx/mo</td>
            <td>${acc.twinDist}</td>
            <td><button class="btn btn-secondary" style="padding: 0.25rem 0.5rem; font-size: 0.75rem;">Analyze</button></td>
        `;
        tr.addEventListener('click', () => openModal(acc));
        tbody.appendChild(tr);
    });

    // Modal Logic
    const modal = document.getElementById('detail-modal');
    const closeBtn = document.getElementById('close-modal');

    closeBtn.addEventListener('click', () => {
        modal.classList.add('hidden');
    });

    modal.addEventListener('click', (e) => {
        if(e.target === modal) modal.classList.add('hidden');
    });

    // Initial render of heatmap
    renderHeatmap();
});

function openModal(acc) {
    const modal = document.getElementById('detail-modal');
    
    // Populate header
    document.getElementById('modal-acct-title').innerText = acc.id + ' Analysis';
    const badge = document.getElementById('modal-risk-badge');
    badge.className = 'badge ' + acc.risk.toLowerCase();
    badge.innerText = acc.risk + ' Risk';

    // Populate subscores
    document.getElementById('score-vel').style.width = acc.score_vel + '%';
    document.getElementById('score-if').style.width = acc.score_if + '%';
    document.getElementById('score-vae').style.width = acc.score_vae + '%';

    // Populate Twin Comparison
    document.getElementById('mule-bal').innerText = acc.mule_bal;
    document.getElementById('mule-vel').innerText = acc.mule_vel;
    document.getElementById('mule-occ').innerText = acc.occ;

    document.getElementById('twin-bal').innerText = acc.twin_bal;
    document.getElementById('twin-vel').innerText = acc.twin_vel;
    document.getElementById('twin-occ').innerText = acc.occ;

    modal.classList.remove('hidden');

    // Render cluster graph dynamically
    setTimeout(renderClusterGraph, 100);
}

// ==========================================
// ECHARTS GRAPHS
// ==========================================

function renderHeatmap() {
    const chartDom = document.getElementById('heatmap-chart');
    if (!chartDom) return;
    const myChart = echarts.init(chartDom);

    // Generate random heatmap data for recruitment hotspots
    const hours = ['12a', '2a', '4a', '6a', '8a', '10a', '12p', '2p', '4p', '6p', '8p', '10p'];
    const days = ['Saturday', 'Friday', 'Thursday', 'Wednesday', 'Tuesday', 'Monday', 'Sunday'];
    
    const data = [];
    for (let i = 0; i < 7; i++) {
        for (let j = 0; j < 12; j++) {
            // Higher concentration on weekends and late night
            let val = Math.floor(Math.random() * 10);
            if (i < 2 || j < 4) val += 15; 
            data.push([j, i, val]);
        }
    }

    const option = {
        backgroundColor: 'transparent',
        tooltip: { position: 'top' },
        grid: { height: '70%', top: '10%' },
        xAxis: {
            type: 'category',
            data: hours,
            splitArea: { show: true }
        },
        yAxis: {
            type: 'category',
            data: days,
            splitArea: { show: true }
        },
        visualMap: {
            min: 0, max: 30, calculable: true, orient: 'horizontal', left: 'center', bottom: '0%',
            inRange: { color: ['#f8fafc', '#d97706', '#e11d48'] }
        },
        series: [{
            name: 'Recruitment Activity',
            type: 'heatmap',
            data: data,
            label: { show: true },
            emphasis: {
                itemStyle: { shadowBlur: 10, shadowColor: 'rgba(0, 0, 0, 0.5)' }
            }
        }]
    };

    myChart.setOption(option);
    window.addEventListener('resize', () => myChart.resize());
}

function renderClusterGraph() {
    const chartDom = document.getElementById('cluster-chart');
    if (!chartDom) return;
    // Dispose previous instance if exists so we can re-render fresh
    echarts.dispose(chartDom);
    const myChart = echarts.init(chartDom);

    // Generate a mini cluster network
    const nodes = [];
    const links = [];
    
    // Center node (Mule)
    nodes.push({ id: '0', name: 'Suspect Mule', symbolSize: 20, itemStyle: { color: '#e11d48' } });
    
    // Connected nodes
    for(let i=1; i<=15; i++) {
        const isMule = Math.random() > 0.8;
        nodes.push({
            id: i.toString(),
            name: isMule ? 'Linked Mule' : 'Legit Node',
            symbolSize: isMule ? 12 : 8,
            itemStyle: { color: isMule ? '#d97706' : '#0284c7' }
        });
        
        // Link to center
        if (Math.random() > 0.3) {
            links.push({ source: '0', target: i.toString() });
        }
        
        // Random interlinks
        if (i > 1 && Math.random() > 0.7) {
            links.push({ source: i.toString(), target: (i-1).toString() });
        }
    }

    const option = {
        backgroundColor: 'transparent',
        tooltip: {},
        series: [
            {
                type: 'graph',
                layout: 'force',
                nodes: nodes,
                links: links,
                roam: true,
                label: { position: 'right' },
                force: { repulsion: 100, edgeLength: 30 },
                lineStyle: { color: '#7c3aed', curveness: 0.3, opacity: 0.5 }
            }
        ]
    };

    myChart.setOption(option);
}
