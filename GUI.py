import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, TextBox
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from sklearn.linear_model import LinearRegression

# ==========================================
# 1. APP STATE MANAGEMENT
# ==========================================
class OCTAnalysisApp:
    def __init__(self):
        # Adjusted Parameters (More Sensitive)
        self.sigma = 4
        self.min_height = 0.01      # LOWERED from 0.04 to catch smaller peaks
        self.min_distance = 20      # LOWERED from 50 to catch close peaks
        self.peak_width_1 = 30
        self.peak_width_2 = 15
        
        # Data
        self.sample_df = None
        self.blank_df = None
        self.auto_time_shift = 0.0
        self.auto_vert_shift = 0.0
        
        # GUI Refs
        self.line_noise = None
        self.txt_results = None

app = OCTAnalysisApp()

# ==========================================
# 2. COMPUTATION ENGINE (With Error Checking)
# ==========================================
def run_halapit_analysis(manual_time_shift, manual_vert_shift):
    if app.sample_df is None: 
        return None, "No Data Loaded"

    print("\n" + "="*40)
    print(f"ANALYZING... (Manual Shifts -> T: {manual_time_shift:.5f}, V: {manual_vert_shift:.5f})")

    # --- 1. ALIGNMENT ---
    total_time_shift = app.auto_time_shift + manual_time_shift
    total_vert_shift = app.auto_vert_shift + manual_vert_shift
    
    data_aligned = app.sample_df.copy()
    blank_aligned = app.blank_df.copy()
    
    data_aligned['Time (s)'] -= total_time_shift
    blank_aligned['Smooth Noise (V)'] += total_vert_shift

    # --- 2. MERGE ---
    merged = pd.merge_asof(data_aligned.sort_values('Time (s)'), 
                           blank_aligned.sort_values('Time (s)'), 
                           on='Time (s)', 
                           direction='nearest')
    
    # Calculate Relative Signal
    merged['Relative Signal (V)'] = merged['Smooth Signal (V)'] - merged['Smooth Noise (V)']
    
    # Check if Signal is Negative (Common User Error)
    avg_sig = merged['Relative Signal (V)'].mean()
    if avg_sig < -0.01:
        print("WARNING: Signal is mostly negative! Move Orange Line DOWN.")

    # Normalize start to 0
    merged['Relative Signal (V)'] -= merged['Relative Signal (V)'].iloc[0]

    # --- 3. CONVERSION ---
    merged['Depth (mm)'] = merged['Time (s)'] * 2.0747 * 1000
    merged['Ln(Relative Signal)'] = np.log(merged['Relative Signal (V)'].clip(lower=1e-10))
    merged['Ln(Relative Signal)'] -= merged['Ln(Relative Signal)'].mean()

    # --- 4. PEAK DETECTION ---
    # We use a lower height threshold here to be safe
    peaks, properties = find_peaks(merged['Relative Signal (V)'], height=app.min_height, distance=app.min_distance)
    
    num_peaks = len(peaks)
    print(f"Peaks Found: {num_peaks} at indices {peaks}")
    
    # ERROR HANDLING
    if num_peaks == 0:
        return None, "ERROR: 0 Peaks found.\n\nFix:\n1. Move Orange Line DOWN (Vertical).\n2. Ensure Blue Peaks are visible."
    
    if num_peaks == 1:
        return None, "ERROR: Only 1 Peak found.\nNeed Surface + 1 Layer."

    # --- 5. CALCULATION ---
    ext1, ext2, thickness = 0, 0, 0
    p1, p2 = None, None
    X1, Y1, X2, Y2 = [], [], [], []

    if num_peaks >= 2:
        # Assumption: Peak[0] is Surface/Noise, Peak[1] is Layer 1
        # If your data has NO surface peak, change this to p1 = peaks[0]
        p1 = peaks[1] 
        p2 = peaks[2] if num_peaks > 2 else None
        
        # Fallback: If p1 is None (index out of bounds), use peak[0]
        if num_peaks == 2 and p2 is None:
             # If only 2 peaks exist, they might be Surface + Layer 1
             # So we compute Extinction for Layer 1
             pass

        def get_coeff(idx, width):
            if idx is None: return 0, [], []
            end = min(idx + width, len(merged) - 1)
            X = merged['Depth (mm)'].iloc[idx:end].values.reshape(-1, 1)
            Y = merged['Ln(Relative Signal)'].iloc[idx:end].values.reshape(-1, 1)
            model = LinearRegression()
            model.fit(X, Y)
            return abs(model.coef_[0][0] / 2), X, model.predict(X)

        ext1, X1, Y1 = get_coeff(p1, app.peak_width_1)
        ext2, X2, Y2 = get_coeff(p2, app.peak_width_2)

        # Thickness
        d1 = merged['Depth (mm)'].iloc[p1]
        d2 = merged['Depth (mm)'].iloc[p2] if p2 else d1
        thickness = abs(d2 - d1)
    
    # Save Results
    pd.DataFrame({
        'Metric': ['Extinction 1', 'Extinction 2', 'Thickness'],
        'Value': [ext1, ext2, thickness]
    }).to_csv('analysis_results.csv', index=False)

    return (merged, (ext1, ext2, thickness), (X1, Y1, X2, Y2), (p1, p2)), "Success"

# ==========================================
# 3. VISUALIZATION
# ==========================================
def show_notebook_visuals(merged, metrics, fits, peaks):
    ext1, ext2, thick = metrics
    X1, Y1, X2, Y2 = fits
    p1, p2 = peaks
    
    fig_vis, axs = plt.subplots(2, 2, figsize=(16, 10))
    fig_vis.suptitle(f"Analysis Results (Thick: {thick:.3f}mm | Ext1: {ext1:.1f} | Ext2: {ext2:.1f})", fontsize=16)

    # 1. Merged
    ax = axs[0, 0]
    ax.plot(merged['Time (s)'], merged['Relative Signal (V)'], label='Merged Signal', color='#1f77b4')
    ax.set_title('Merged Signal')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Signal (V)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Log
    ax = axs[0, 1]
    ax.plot(merged['Depth (mm)'], merged['Ln(Relative Signal)'], label='Ln(Relative Signal)', color='#1f77b4')
    ax.set_title('Logarithmic Plot')
    ax.set_xlabel('Depth (mm)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Fits
    ax = axs[1, 0]
    ax.plot(merged['Depth (mm)'], merged['Ln(Relative Signal)'], label='Ln(Relative Signal)', color='#1f77b4')
    if len(X1) > 0: ax.plot(X1, Y1, 'r-', label='Best-fit First Peak')
    if len(X2) > 0: ax.plot(X2, Y2, 'g-', label='Best-fit Second Peak')
    ax.set_title('Best-fit Lines')
    ax.set_xlabel('Depth (mm)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Thickness
    ax = axs[1, 1]
    ax.plot(merged['Depth (mm)'], merged['Ln(Relative Signal)'], label='Ln(Relative Signal)', color='#1f77b4')
    if p1 and p2:
        d1 = merged['Depth (mm)'].iloc[p1]
        d2 = merged['Depth (mm)'].iloc[p2]
        v1 = merged['Ln(Relative Signal)'].iloc[p1]
        v2 = merged['Ln(Relative Signal)'].iloc[p2]
        ax.scatter([d1, d2], [v1, v2], color=['red', 'blue'], s=100, zorder=5, label=f'Thickness: {thick:.4f} mm')
    ax.set_title('Thickness Estimation')
    ax.set_xlabel('Depth (mm)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# ==========================================
# 4. GUI LAYOUT
# ==========================================
fig = plt.figure(figsize=(12, 8))
plt.subplots_adjust(left=0.1, bottom=0.35, top=0.85)

# Header
ax_box_s = plt.axes([0.15, 0.9, 0.3, 0.04])
ax_box_b = plt.axes([0.50, 0.9, 0.3, 0.04])
ax_load  = plt.axes([0.82, 0.9, 0.1, 0.04])

txt_sample = TextBox(ax_box_s, 'Sample:', initial='O150AA.csv')
txt_blank  = TextBox(ax_box_b, 'Blank:', initial='O150AX.csv')
btn_load   = Button(ax_load, 'Load Data', color='lightblue', hovercolor='blue')

# Main Plot
ax_align = plt.axes([0.1, 0.45, 0.8, 0.4])
ax_align.set_title("Manual Alignment (Load Data First)")
ax_align.grid(True, alpha=0.3)

# Results
ax_res = plt.axes([0.65, 0.05, 0.3, 0.2])
ax_res.axis('off')
app.txt_results = ax_res.text(0, 1, "Results will appear here...", fontsize=12, verticalalignment='top', color='red')

# Sliders
ax_t = plt.axes([0.15, 0.25, 0.4, 0.03])
ax_f = plt.axes([0.15, 0.20, 0.4, 0.03])
ax_v = plt.axes([0.15, 0.15, 0.4, 0.03])
ax_run = plt.axes([0.15, 0.05, 0.4, 0.06])

s_time = Slider(ax_t, 'Time Coarse', -0.001, 0.001, valinit=0)
s_fine = Slider(ax_f, 'Time Fine', -0.0001, 0.001, valinit=0)
s_vert = Slider(ax_v, 'Vertical', -0.1, 0.1, valinit=0)
btn_run = Button(ax_run, 'Update Analysis & Visualize', color='lightgreen', hovercolor='green')

# ==========================================
# 5. HANDLERS
# ==========================================
def load_data_and_autocalc(event):
    print("Loading Files...")
    try:
        b_raw = pd.read_csv(txt_blank.text)
        s_raw = pd.read_csv(txt_sample.text)
        
        if b_raw.shape[1] > 4: b_raw = b_raw.iloc[:, [3, 4]]
        b_raw.columns = ['Time (s)', 'Noise (V)']
        b_raw['Smooth Noise (V)'] = gaussian_filter1d(b_raw['Noise (V)'], sigma=app.sigma)
        app.blank_df = b_raw

        if s_raw.shape[1] > 4: s_raw = s_raw.iloc[:, [3, 4]]
        s_raw.columns = ['Time (s)', 'Signal (V)']
        s_raw['Smooth Signal (V)'] = gaussian_filter1d(s_raw['Signal (V)'], sigma=app.sigma)
        app.sample_df = s_raw
        
        # Auto-Alignment
        p_s = app.sample_df['Smooth Signal (V)'].idxmax()
        p_b = app.blank_df['Smooth Noise (V)'].idxmax()
        app.auto_time_shift = app.blank_df['Time (s)'].iloc[p_b] - app.sample_df['Time (s)'].iloc[p_s]
        
        v_s = app.sample_df['Smooth Signal (V)'].min()
        v_b = app.blank_df['Smooth Noise (V)'].min()
        app.auto_vert_shift = v_s - v_b

        # Plot Initial
        ax_align.cla()
        ax_align.set_title("Alignment Check (Blue=Sample, Orange=Noise)")
        ax_align.plot(app.sample_df['Time (s)'], app.sample_df['Smooth Signal (V)'], label='Sample', color='#1f77b4')
        
        t_vis = app.blank_df['Time (s)'] - app.auto_time_shift
        v_vis = app.blank_df['Smooth Noise (V)'] + app.auto_vert_shift
        app.line_noise, = ax_align.plot(t_vis, v_vis, label='Noise (Aligned)', color='#ff7f0e', alpha=0.8)
        
        ax_align.legend(loc='upper right')
        ax_align.grid(True, alpha=0.3)
        fig.canvas.draw_idle()
        
        # Initial Check
        res, msg = run_halapit_analysis(0, 0)
        if res:
            metrics = res[1]
            app.txt_results.set_text(f"Auto-Calc:\nExt1: {metrics[0]:.2f}\nThick: {metrics[2]:.3f} mm")
            app.txt_results.set_color('black')
        else:
            app.txt_results.set_text(msg)
            app.txt_results.set_color('red')

    except Exception as e:
        print(f"Error Loading: {e}")
        app.txt_results.set_text(f"Error: {e}")

def update_visual_alignment(val):
    if app.sample_df is None: return
    man_t = s_time.val + s_fine.val
    man_v = s_vert.val
    
    new_t = app.blank_df['Time (s)'] - (app.auto_time_shift + man_t)
    new_v = app.blank_df['Smooth Noise (V)'] + (app.auto_vert_shift + man_v)
    app.line_noise.set_xdata(new_t)
    app.line_noise.set_ydata(new_v)
    fig.canvas.draw_idle()

def final_computation(event):
    man_t = s_time.val + s_fine.val
    man_v = s_vert.val
    
    # RUN ANALYSIS
    res, msg = run_halapit_analysis(man_t, man_v)
    
    if res:
        merged, metrics, fits, peaks = res
        app.txt_results.set_text(f"RESULTS:\nExt1: {metrics[0]:.2f}\nExt2: {metrics[1]:.2f}\nThick: {metrics[2]:.3f} mm")
        app.txt_results.set_color('green')
        show_notebook_visuals(merged, metrics, fits, peaks)
    else:
        # SHOW ERROR IN UI
        app.txt_results.set_text(msg)
        app.txt_results.set_color('red')

btn_load.on_clicked(load_data_and_autocalc)
s_time.on_changed(update_visual_alignment)
s_fine.on_changed(update_visual_alignment)
s_vert.on_changed(update_visual_alignment)
btn_run.on_clicked(final_computation)

plt.show()