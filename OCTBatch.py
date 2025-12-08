# ==========================================
# 1. SYSTEM CONFIGURATION
# ==========================================
import matplotlib
matplotlib.use('TkAgg') # Fixes macOS/Windows crash issues

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, TextBox, CheckButtons
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from sklearn.linear_model import LinearRegression
import tkinter as tk
from tkinter import filedialog, ttk
import os
import glob
from datetime import datetime

# ==========================================
# 2. ANALYSIS LOGIC
# ==========================================
class AnalysisEngine:
    def __init__(self):
        self.SIGMA = 5
        self.PEAK_WIDTH_1 = 20
        self.PEAK_WIDTH_2 = 20
        self.PROMINENCE = 0.05
        self.DISTANCE = 40
    
    def load_and_smooth(self, filepath):
        try:
            # Skip if file is empty
            if os.stat(filepath).st_size == 0:
                print(f"Skipping empty file: {os.path.basename(filepath)}")
                return None

            df = pd.read_csv(filepath)
            
            # Check if we have enough columns (Needs at least 4 to access index 3)
            if df.shape[1] < 4:
                print(f"Skipping {os.path.basename(filepath)}: Not enough columns (Found {df.shape[1]})")
                return None
                
            # Select Columns 3 and 4 (Time and Voltage)
            df = df.iloc[:, [3, 4]]
            df.columns = ['Time (s)', 'Volts']
            
            # Ensure numeric
            df['Time (s)'] = pd.to_numeric(df['Time (s)'], errors='coerce')
            df['Volts'] = pd.to_numeric(df['Volts'], errors='coerce')
            df = df.dropna()

            df['Smooth'] = gaussian_filter1d(df['Volts'], sigma=self.SIGMA)
            return df
        except Exception as e:
            print(f"Error loading {os.path.basename(filepath)}: {e}")
            return None

    def auto_align_shift(self, s_df, b_df):
        try:
            prom_s = self.PROMINENCE * np.max(s_df['Smooth'])
            p_s, _ = find_peaks(s_df['Smooth'], prominence=prom_s, distance=self.DISTANCE)
            
            prom_b = self.PROMINENCE * np.max(b_df['Smooth'])
            p_b, _ = find_peaks(b_df['Smooth'], prominence=prom_b, distance=self.DISTANCE)
            
            if len(p_s) > 0 and len(p_b) > 0:
                return s_df['Time (s)'].iloc[p_s[0]] - b_df['Time (s)'].iloc[p_b[0]]
            return 0.0
        except:
            return 0.0

    def run_analysis(self, s_df, b_df, time_shift):
        try:
            # 1. ALIGNMENT
            b_time_shifted = b_df['Time (s)'] + time_shift
            noise_interp = np.interp(s_df['Time (s)'], b_time_shifted, b_df['Smooth'])
            
            aligned = pd.DataFrame({
                'Time (s)': s_df['Time (s)'],
                'Signal': s_df['Smooth'],
                'Noise': noise_interp
            })

            # 2. SUBTRACTION & LOG
            aligned['Relative'] = aligned['Signal'] - aligned['Noise']
            aligned['Depth'] = aligned['Time (s)'] * 2.0747 * 1000
            aligned['Ln_Signal'] = np.log(aligned['Relative'].clip(lower=1e-10))
            aligned['Ln_Signal'] -= aligned['Ln_Signal'].mean()

            # 3. PEAK DETECTION (Raw)
            prom = self.PROMINENCE * np.max(aligned['Signal'])
            peaks, _ = find_peaks(aligned['Signal'], prominence=prom, distance=self.DISTANCE)

            # 4. METRICS
            ext1, ext2, thick = 0, 0, 0
            p1, p2 = None, None
            fits = ([], [], [], []) 

            if len(peaks) >= 2:
                try:
                    p1 = peaks[1]
                    p2 = peaks[2] if len(peaks) > 2 else None
                except IndexError:
                    p1 = peaks[0]
            
            if p1 is not None:
                def get_slope(idx, width):
                    if idx is None: return 0, [], []
                    end = min(idx + width, len(aligned) - 1)
                    X = aligned['Depth'].iloc[idx:end].values.reshape(-1, 1)
                    Y = aligned['Ln_Signal'].iloc[idx:end].values.reshape(-1, 1)
                    model = LinearRegression()
                    model.fit(X, Y)
                    return abs(model.coef_[0][0] / 2), X, model.predict(X)

                ex1, x1, y1 = get_slope(p1, self.PEAK_WIDTH_1)
                ex2, x2, y2 = get_slope(p2, self.PEAK_WIDTH_2)
                
                ext1, ext2 = ex1, ex2
                fits = (x1, y1, x2, y2)
                
                d1 = aligned['Depth'].iloc[p1]
                if p2 is not None:
                    d2 = aligned['Depth'].iloc[p2]
                    thick = abs(d2 - d1)

            return {
                'aligned_df': aligned,
                'metrics': (ext1, ext2, thick),
                'fits': fits,
                'peaks': (p1, p2, peaks)
            }

        except Exception as e:
            print(f"Analysis Failed: {e}")
            return None

# ==========================================
# 3. GUI APPLICATION
# ==========================================
class AppGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("OCT Batch Analysis Tool (Fixed)")
        self.root.geometry("1400x900")
        
        self.engine = AnalysisEngine()
        self.blank_df = None
        self.batch_data = {} 

        # --- LAYOUT ---
        self.frame_left = tk.Frame(root, width=300, bg="#f0f0f0")
        self.frame_left.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        
        self.frame_plot = tk.Frame(root, bg="white")
        self.frame_plot.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.frame_list = tk.Frame(root, width=200, bg="#e0e0e0")
        self.frame_list.pack(side=tk.RIGHT, fill=tk.Y, padx=5, pady=5)

        # --- WIDGETS ---
        tk.Label(self.frame_left, text="1. Master Blank File", bg="#f0f0f0", font=("Arial", 10, "bold")).pack(pady=(10,0))
        self.btn_blank = tk.Button(self.frame_left, text="Select Blank CSV...", command=self.load_blank)
        self.btn_blank.pack(pady=5, fill=tk.X)
        self.lbl_blank = tk.Label(self.frame_left, text="None selected", bg="#f0f0f0", fg="red")
        self.lbl_blank.pack()

        tk.Label(self.frame_left, text="----------------------", bg="#f0f0f0").pack(pady=10)

        tk.Label(self.frame_left, text="2. Batch Analysis", bg="#f0f0f0", font=("Arial", 10, "bold")).pack()
        self.btn_batch = tk.Button(self.frame_left, text="Select Folder & Run", command=self.run_batch, bg="orange")
        self.btn_batch.pack(pady=5, fill=tk.X)
        
        self.lbl_status = tk.Label(self.frame_left, text="Ready", bg="#f0f0f0", fg="blue")
        self.lbl_status.pack(pady=10)
        
        # --- LISTBOX ---
        tk.Label(self.frame_list, text="Results (Click to View)", bg="#e0e0e0", font=("Arial", 10, "bold")).pack(pady=5)
        self.listbox = tk.Listbox(self.frame_list, width=30)
        self.listbox.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.listbox.bind('<<ListboxSelect>>', self.on_preview_select)

        # --- PLOTS ---
        self.fig, self.axs = plt.subplots(2, 2, figsize=(8, 8))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.frame_plot)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.reset_plots()

    def reset_plots(self):
        for ax in self.axs.flatten():
            ax.clear()
            ax.grid(True, alpha=0.3)
        self.axs[0,0].set_title("1. Alignment")
        self.axs[0,1].set_title("2. Log Signal")
        self.axs[1,0].set_title("3. Fit")
        self.axs[1,1].set_title("4. Thickness")
        self.canvas.draw()

    def load_blank(self):
        # Allow both lowercase and uppercase CSV
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv *.CSV")])
        if path:
            self.blank_df = self.engine.load_and_smooth(path)
            if self.blank_df is not None:
                self.lbl_blank.config(text=os.path.basename(path), fg="green")
            else:
                self.lbl_blank.config(text="Invalid Blank File", fg="red")

    def run_batch(self):
        if self.blank_df is None:
            self.lbl_status.config(text="Load Blank First!", fg="red")
            return

        folder = filedialog.askdirectory(title="Select Folder")
        if not folder: return

        # Timestamped Output Folder
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        res_folder = os.path.join(folder, f"Results_{timestamp}")
        plot_folder = os.path.join(res_folder, "Plots")
        os.makedirs(plot_folder, exist_ok=True)

        # Robust File Finding (Case Insensitive)
        files = []
        for ext in ["*.csv", "*.CSV", "*.Csv"]:
            files.extend(glob.glob(os.path.join(folder, ext)))
        files = sorted(list(set(files))) # Remove duplicates
        
        # Exclude results files
        files = [f for f in files if "Batch_Results" not in f and "Results_" not in f]
        
        if not files:
            self.lbl_status.config(text="No CSV files found!", fg="red")
            print("Debug: No CSV files found in selected folder.")
            return

        self.listbox.delete(0, tk.END)
        self.batch_data = {}
        log_data = []

        self.lbl_status.config(text=f"Processing {len(files)} files...", fg="orange")
        self.root.update()

        count = 0
        for fpath in files:
            fname = os.path.basename(fpath)
            if fname == self.lbl_blank.cget("text"): continue

            print(f"Processing {fname}...")
            s_df = self.engine.load_and_smooth(fpath)
            if s_df is None: continue

            t_shift = self.engine.auto_align_shift(s_df, self.blank_df)
            res = self.engine.run_analysis(s_df, self.blank_df, t_shift)
            
            if res:
                self.batch_data[fname] = res
                self.listbox.insert(tk.END, fname)
                
                ext1, ext2, thick = res['metrics']
                log_data.append({
                    'File': fname, 'Ext1': ext1, 'Ext2': ext2, 'Thickness': thick
                })

                self.plot_result(res, fname, save_path=os.path.join(plot_folder, f"{fname}.png"))
                count += 1
                self.root.update()

        if log_data:
            df_log = pd.DataFrame(log_data)
            df_log.to_csv(os.path.join(res_folder, "Batch_Results.csv"), index=False)
            self.lbl_status.config(text=f"Done! {count} files. Saved to folder.", fg="green")
        else:
            self.lbl_status.config(text="Failed: All files invalid.", fg="red")

    def plot_result(self, res, title, save_path=None):
        for ax in self.axs.flatten(): ax.clear()

        aligned = res['aligned_df']
        ext1, ext2, thick = res['metrics']
        x1, y1, x2, y2 = res['fits']
        p1, p2, all_peaks = res['peaks']

        # 1. Alignment
        ax = self.axs[0,0]
        ax.plot(aligned['Time (s)'], aligned['Signal'], label='Signal', color='#1f77b4')
        ax.plot(aligned['Time (s)'], aligned['Noise'], label='Aligned Noise', color='#ff7f0e', alpha=0.7)
        ax.set_title(f"Alignment: {title}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 2. Log Signal
        ax = self.axs[0,1]
        ax.plot(aligned['Depth'], aligned['Ln_Signal'], color='purple')
        ax.set_title("Logarithmic Signal")
        ax.grid(True, alpha=0.3)

        # 3. Fits
        ax = self.axs[1,0]
        ax.plot(aligned['Depth'], aligned['Ln_Signal'], color='lightgray')
        if len(x1) > 0: ax.plot(x1, y1, 'g-', lw=2, label=f'P1 ({ext1:.1f})')
        if len(x2) > 0: ax.plot(x2, y2, 'r-', lw=2, label=f'P2 ({ext2:.1f})')
        ax.set_title("Extinction Fit")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 4. Thickness
        ax = self.axs[1,1]
        ax.plot(aligned['Depth'], aligned['Ln_Signal'], color='lightblue')
        if p1: ax.scatter(aligned['Depth'].iloc[p1], aligned['Ln_Signal'].iloc[p1], c='r', s=50)
        if p2: ax.scatter(aligned['Depth'].iloc[p2], aligned['Ln_Signal'].iloc[p2], c='b', s=50)
        ax.set_title(f"Thick: {thick:.4f} mm")
        ax.grid(True, alpha=0.3)

        self.fig.tight_layout()

        if save_path:
            self.fig.savefig(save_path)
        
        self.canvas.draw()

    def on_preview_select(self, event):
        selection = self.listbox.curselection()
        if not selection: return
        fname = self.listbox.get(selection[0])
        if fname in self.batch_data:
            self.plot_result(self.batch_data[fname], fname)

if __name__ == "__main__":
    root = tk.Tk()
    app = AppGUI(root)
    root.mainloop()