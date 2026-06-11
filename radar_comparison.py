import matplotlib.pyplot as plt
import numpy as np

# Data
labels = ['Detection Latency', 'Explainability', 'Mule Recruitment', 'Adaptability', 'Network Awareness', 'Compliance']
num_vars = len(labels)

# Scores (1-10)
systems = {
    'Traditional Rule Engine': [9, 10, 2, 2, 1, 9],
    'Traditional AML System':  [4, 8, 4, 4, 3, 10],
    'Graph-Only Detection':    [3, 5, 7, 6, 10, 4],
    'COMPASS Hybrid':          [7, 8, 9, 9, 8, 9]
}

# Colors matching dashboard theme
colors = {
    'Traditional Rule Engine': '#94a3b8',  # Muted slate
    'Traditional AML System':  '#fbbf24',  # Amber
    'Graph-Only Detection':    '#38bdf8',  # Sky blue
    'COMPASS Hybrid':          '#f43f5e'   # Rose red (vibrant)
}

# Compute angle for each axis
angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
angles += angles[:1] # complete the loop

plt.style.use('default')
fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(polar=True), facecolor='white')
ax.set_facecolor('white')

# Draw one axe per variable and add labels
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels, color='black', size=11, weight='bold')

# Draw ylabels
ax.set_rlabel_position(0)
plt.yticks([2, 4, 6, 8, 10], ["2", "4", "6", "8", "10"], color="#94a3b8", size=9)
plt.ylim(0, 10)

# Plot data
for name, data in systems.items():
    values = data + data[:1] # complete loop
    color = colors[name]
    
    # Plot line
    linewidth = 2.5 if name == 'COMPASS Hybrid' else 1.5
    ax.plot(angles, values, color=color, linewidth=linewidth, linestyle='solid', label=name)
    
    # Fill area (only for COMPASS to make it stand out)
    if name == 'COMPASS Hybrid':
        ax.fill(angles, values, color=color, alpha=0.25)
    else:
        ax.fill(angles, values, color=color, alpha=0.05)

# Add legend
plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), facecolor='white', edgecolor='gray', labelcolor='black')

plt.title('Cybersecurity Architecture Comparison\n', size=16, color='black', weight='bold')
plt.tight_layout()

# Save
plt.savefig('Outputs_Light_Mode/radar_comparison.png', dpi=150, facecolor='white', bbox_inches='tight')
print("Saved Outputs_Light_Mode/radar_comparison.png")
