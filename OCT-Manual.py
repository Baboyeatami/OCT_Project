# ==========================================
# 1. SYSTEM SETUP (Mac/Windows Compatible)
# ==========================================
import matplotlib
matplotlib.use('TkAgg') # Prevents crashing on macOS

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, TextBox
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from sklearn.linear_model import LinearRegression
import tkinter as tk
from tkinter import filedialog
import os
import glob
from datetime import datetime

# ==========================================
# 2. APP STATE
# ==========================================
class OCTAnalysisApp:
    def __init__(self):
        # Parameters
        self.sigma = 5
        self.peak_width_first = 20
        self.peak_width_second = 20
        self.prominence_factor = 0.05
        self.peak_distance = 40
        
        # Data Containers
        self.sample_df = None
        self.blank_df = None
        self.sample_path = "" # Full path to save logs
        self.sample_name = ""
        self.blank_name = ""
        
        # Offsets
        self.auto_time_shift = 0.0
        self.auto_vert_shift = 0.0
        
        # UI References
        self.txt_results = None

app = OCTAnalysisApp()
root = tk.Tk()
root.withdraw() # Hide main Tk window

# ==========================================
# 3. COMPUTATION ENGINE
# ==========================================
def process_data(s_df, b_df, total_t, total_v):
    """ Performs Alignment, Subtraction, Log, Peak Detect, Regression """
    try:
        # 1. Align
        # Shift Blank Time & Volts
        b_t_shifted = b_df['Time (s)'] + total_t
        b_v_shifted = b_df['Noise (V)'] + total_v
        
        # Interpolate Blank onto Sample
        interp_noise = np.interp(s_df['Time (s)'], b_t_shifted, b_v_shifted)
        
        aligned = pd.DataFrame({
            'Time (s)': s_df['Time (s)'],
            'Signal (V)': s_df['Signal (V)'],
            'Aligned Noise (V)': interp_noise
        })

        # 2. Subtract
        aligned['Relative Signal (V)'] = aligned['Signal (V)'] - aligned['Aligned Noise (V)']
        
        # 3. Log Transform & Depth
        aligned['Depth (mm)'] = aligned['Time (s)'] * 2.0747 * 1000
        aligned['Ln(Relative Signal)'] = np.log(aligned['Relative Signal (V)'].clip(lower=1e-10))
        aligned['Ln(Relative Signal)'] -= aligned['Ln(Relative Signal)'].mean()

        # 4. Peaks (Raw Signal)
        prom = app.prominence_factor * np.max(aligned['Signal (V)'])
        peaks, _ = find_peaks(aligned['Signal (V)'], prominence=prom, distance=app.peak_distance)

        # 5. Metrics
        ext1, ext2, thickness = 0, 0, 0
        p1, p2 = None, None
        X1, Y1, X2, Y2 = [], [], [], []

        if len(peaks) >= 3:
            p1, p2 = peaks[1], peaks[2]
        elif len(peaks) == 2:
            p1 = peaks[1]

        if p1 is not None:
            def get_reg(idx, width):
                if idx is None: return 0, [], []
                end = min(idx + width, len(aligned) - 1)
                X = aligned['Depth (mm)'].iloc[idx:end].values.reshape(-1, 1)
                Y = aligned['Ln(Relative Signal)'].iloc[idx:end].values.reshape(-1, 1)
                model = LinearRegression()
                model.fit(X, Y)
                return abs(model.coef_[0][0] / 2), X, model.predict(X)

            ext1, X1, Y1 = get_reg(p1, app.peak_width_first)
            ext2, X2, Y2 = get_reg(p2, app.peak_width_second)

            d1 = aligned['Depth (mm)'].iloc[p1]
            if p2:
                d2 = aligned['Depth (mm)'].iloc[p2]
                thickness = abs(d2 - d1)

        return (aligned, (ext1, ext2, thickness), (X1, Y1, X2, Y2), (p1, p2), peaks)

    except Exception as e:
        print(f"Calc Error: {e}")
        return None

def auto_align(s_df, b_df):
    """ Calculates initial time shift """
    try:
        prom_s = app.prominence_factor * np.max(s_df['Signal (V)'])
        p_s, _ = find_peaks(s_df['Signal (V)'], prominence=prom_s, distance=app.peak_distance)
        
        prom_b = app.prominence_factor * np.max(b_df['Noise (V)'])
        p_b, _ = find_peaks(b_df['Noise (V)'], prominence=prom_b, distance=app.peak_distance)
        
        t_shift = 0.0
        if len(p_s) > 0 and len(p_b) > 0:
            t_shift = s_df['Time (s)'].iloc[p_s[0]] - b_df['Time (s)'].iloc[p_b[0]]
            
        return t_shift
    except:
        return 0.0

# ==========================================
# 4. LOGGING FUNCTION
# ==========================================
def log_result(filename, blankname, ext1, ext2, thick, log_type="Manual"):
    """ Saves results to CSV in the same folder as the sample """
    try:
        folder = os.path.dirname(app.sample_path) if app.sample_path else "."
        log_name = f"{log_type}_Analysis_Log.csv"
        full_log_path = os.path.join(folder, log_name)
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        new_row = {
            'Timestamp': timestamp,
            'File Name': filename,
            'Blank Name': blankname,
            'Extinction 1': ext1,
            'Extinction 2': ext2,
            'Thickness (mm)': thick
        }
        
        df = pd.DataFrame([new_row])
        
        if os.path.exists(full_log_path):
            df.to_csv(full_log_path, mode='a', header=False, index=False)
        else:
            df.to_csv(full_log_path, mode='w', header=True, index=False)
            
        print(f"Logged to: {full_log_path}")
        return full_log_path
    except Exception as e:
        print(f"Logging Failed: {e}")
        return None

# ==========================================
# 5. BATCH PROCESS
# ==========================================
def run_batch(folder_path, blank_path):
    print(f"\nBatch Processing Folder: {folder_path}")
    
    # Load Master Blank
    try:
        b_raw = pd.read_csv(blank_path)
        if b_raw.shape[1] > 4: b_raw = b_raw.iloc[:, [3, 4]]
        b_raw.columns = ['Time (s)', 'Noise (V)']
        b_raw['Noise (V)'] = gaussian_filter1d(b_raw['Noise (V)'], sigma=app.sigma)
    except:
        print("Error loading Master Blank")
        return

    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    csv_files = [f for f in csv_files if os.path.abspath(f).lower() != os.path.abspath(blank_path).lower()]
    
    results = []
    
    for fpath in csv_files:
        fname = os.path.basename(fpath)
        try:
            s_raw = pd.read_csv(fpath)
            if s_raw.shape[1] > 4: s_raw = s_raw.iloc[:, [3, 4]]
            s_raw.columns = ['Time (s)', 'Signal (V)']
            s_raw['Signal (V)'] = gaussian_filter1d(s_raw['Signal (V)'], sigma=app.sigma)
            
            # Auto Align
            t_shift = auto_align(s_raw, b_raw)
            
            # Compute
            res = process_data(s_raw, b_raw, t_shift, 0)
            
            if res:
                metrics = res[1]
                results.append({
                    'File Name': fname,
                    'Blank': os.path.basename(blank_path),
                    'Ext1': metrics[0],
                    'Ext2': metrics[1],
                    'Thickness': metrics[2]
                })
                print(f"Processed: {fname}")
        except:
            print(f"Skipped: {fname}")

    # Save Batch Log
    if results:
        log_path = os.path.join(folder_path, "Batch_Results_Log.csv")
        pd.DataFrame(results).to_csv(log_path, index=False)
        app.txt_results.set_text(f"Batch Done!\nLog: {os.path.basename(log_path)}")
        app.txt_results.set_color('blue')
    else:
        app.txt_results.set_text("Batch Failed.")
        app.txt_results.set_color('red')

# ==========================================
# 6. VISUALIZATION
# ==========================================
def show_vis(data_pack):
    aligned, metrics, fits, layers, all_peaks = data_pack
    ext1, ext2, thick = metrics
    X1, Y1, X2, Y2 = fits
    p1, p2 = layers
    
    fig_vis, axs = plt.subplots(2, 2, figsize=(14, 9))
    fig_vis.suptitle(f"Analysis Results (Thickness: {thick:.4f} mm)", fontsize=16)

    # 1. Align
    ax = axs[0, 0]
    ax.plot(aligned['Time (s)'], aligned['Signal (V)'], label='Leaf')
    ax.plot(aligned['Time (s)'], aligned['Aligned Noise (V)'], label='Noise', alpha=0.7)
    if len(all_peaks) > 0:
        ax.scatter(aligned['Time (s)'].iloc[all_peaks], aligned['Signal (V)'].iloc[all_peaks], 
                   c='k', s=20, zorder=5)
    ax.set_title('1. Alignment')
    ax.legend()
    ax.grid(alpha=0.3)

    # 2. Log
    ax = axs[0, 1]
    ax.plot(aligned['Depth (mm)'], aligned['Ln(Relative Signal)'], c='purple')
    ax.set_title('2. Log Signal')
    ax.grid(alpha=0.3)

    # 3. Extinction
    ax = axs[1, 0]
    ax.plot(aligned['Depth (mm)'], aligned['Ln(Relative Signal)'], c='lightgray')
    if len(X1) > 0: ax.plot(X1, Y1, 'g-', lw=2, label=f'Peak 1 ({ext1:.1f})')
    if len(X2) > 0: ax.plot(X2, Y2, 'r-', lw=2, label=f'Peak 2 ({ext2:.1f})')
    ax.set_title('3. Extinction')
    ax.legend()
    ax.grid(alpha=0.3)

    # 4. Thickness
    ax = axs[1, 1]
    ax.plot(aligned['Depth (mm)'], aligned['Ln(Relative Signal)'], c='lightblue')
    if p1: ax.scatter(aligned['Depth (mm)'].iloc[p1], aligned['Ln(Relative Signal)'].iloc[p1], c='r', s=80)
    if p2: ax.scatter(aligned['Depth (mm)'].iloc[p2], aligned['Ln(Relative Signal)'].iloc[p2], c='b', s=80)
    ax.set_title(f'4. Thickness: {thick:.4f}')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# ==========================================
# 7. GUI LAYOUT
# ==========================================
fig = plt.figure(figsize=(13, 8))
plt.subplots_adjust(left=0.1, bottom=0.35, top=0.80)

# File Inputs
ax_box_s = plt.axes([0.15, 0.9, 0.3, 0.04])
ax_btn_s = plt.axes([0.46, 0.9, 0.05, 0.04])
txt_sample = TextBox(ax_box_s, 'Sample:', initial='Select File...')
btn_browse_s = Button(ax_btn_s, '...', color='white', hovercolor='gray')

ax_box_b = plt.axes([0.55, 0.9, 0.3, 0.04])
ax_btn_b = plt.axes([0.86, 0.9, 0.05, 0.04])
txt_blank = TextBox(ax_box_b, 'Blank:', initial='Select File...')
btn_browse_b = Button(ax_btn_b, '...', color='white', hovercolor='gray')

# Load/Batch
ax_load = plt.axes([0.15, 0.84, 0.25, 0.04])
btn_load = Button(ax_load, 'Load & Auto-Align', color='lightblue', hovercolor='blue')

ax_batch = plt.axes([0.55, 0.84, 0.36, 0.04])
btn_batch = Button(ax_batch, 'Batch Process Folder', color='orange', hovercolor='darkorange')

# Plot
ax_align = plt.axes([0.1, 0.45, 0.8, 0.35])
ax_align.set_title("Alignment Check")
ax_align.grid(alpha=0.3)

# Sliders
ax_t = plt.axes([0.15, 0.25, 0.4, 0.03])
ax_f = plt.axes([0.15, 0.20, 0.4, 0.03])
ax_v = plt.axes([0.15, 0.15, 0.4, 0.03])
s_time = Slider(ax_t, 'Time Coarse', -0.001, 0.001, valinit=0)
s_fine = Slider(ax_f, 'Time Fine', -0.0001, 0.0001, valinit=0)
s_vert = Slider(ax_v, 'Vertical', -0.1, 0.1, valinit=0)

# Run
ax_run = plt.axes([0.15, 0.05, 0.4, 0.06])
btn_run = Button(ax_run, 'Run Analysis & Save Log', color='lightgreen', hovercolor='green')

ax_res = plt.axes([0.65, 0.05, 0.3, 0.2])
ax_res.axis('off')
app.txt_results = ax_res.text(0, 1, "Select files...", fontsize=12, verticalalignment='top')

# ==========================================
# 8. HANDLERS
# ==========================================
def browse_s(event):
    root.lift()
    fn = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
    if fn: txt_sample.set_val(fn)

def browse_b(event):
    root.lift()
    fn = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
    if fn: txt_blank.set_val(fn)

def load(event):
    s_path = txt_sample.text
    b_path = txt_blank.text
    if "Select" in s_path or "Select" in b_path: return
    
    try:
        app.sample_path = s_path
        app.sample_name = os.path.basename(s_path)
        app.blank_name = os.path.basename(b_path)
        
        # Load Blank
        b = pd.read_csv(b_path)
        if b.shape[1] > 4: b = b.iloc[:, [3, 4]]
        b.columns = ['Time (s)', 'Noise (V)']
        b['Noise (V)'] = gaussian_filter1d(b['Noise (V)'], sigma=app.sigma)
        app.blank_df = b
        
        # Load Sample
        s = pd.read_csv(s_path)
        if s.shape[1] > 4: s = s.iloc[:, [3, 4]]
        s.columns = ['Time (s)', 'Signal (V)']
        s['Signal (V)'] = gaussian_filter1d(s['Signal (V)'], sigma=app.sigma)
        app.sample_df = s
        
        # Auto Align
        app.auto_time_shift = auto_align(s, b)
        
        s_time.reset(); s_fine.reset(); s_vert.reset()
        update_plot(0)
        
        # Initial Calc
        res = process_data(s, b, app.auto_time_shift, 0)
        if res:
            app.txt_results.set_text(f"Loaded: {app.sample_name}\nAuto-Thick: {res[1][2]:.4f}mm")
            app.txt_results.set_color('black')

    except Exception as e:
        print(e)
        app.txt_results.set_text(f"Error: {e}")

def update_plot(val):
    if app.sample_df is None: return
    tot_t = app.auto_time_shift + s_time.val + s_fine.val
    tot_v = s_vert.val
    
    t_vis = app.blank_df['Time (s)'] + tot_t
    v_vis = app.blank_df['Noise (V)'] + tot_v
    
    ax_align.cla()
    ax_align.set_title(f"Aligning: {app.sample_name}")
    ax_align.plot(app.sample_df['Time (s)'], app.sample_df['Signal (V)'], label='Leaf')
    ax_align.plot(t_vis, v_vis, label='Noise (Aligned)', alpha=0.7)
    ax_align.legend()
    ax_align.grid(alpha=0.3)
    fig.canvas.draw_idle()

def run(event):
    tot_t = app.auto_time_shift + s_time.val + s_fine.val
    tot_v = s_vert.val
    res = process_data(app.sample_df, app.blank_df, tot_t, tot_v)
    
    if res:
        metrics = res[1]
        # LOGGING (New)
        log_path = log_result(app.sample_name, app.blank_name, *metrics, "Manual")
        
        app.txt_results.set_text(f"Done!\nThick: {metrics[2]:.4f}mm\nSaved Log.")
        app.txt_results.set_color('green')
        show_vis(res)
    else:
        app.txt_results.set_text("Failed.")

def batch(event):
    root.lift()
    folder = filedialog.askdirectory()
    if folder:
        if app.blank_df is None:
            app.txt_results.set_text("Error: Load Blank first!")
            return
        run_batch(folder, txt_blank.text)

btn_browse_s.on_clicked(browse_s)
btn_browse_b.on_clicked(browse_b)
btn_load.on_clicked(load)
s_time.on_changed(update_plot)
s_fine.on_changed(update_plot)
s_vert.on_changed(update_plot)
btn_run.on_clicked(run)
btn_batch.on_clicked(batch)

plt.show()