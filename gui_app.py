import customtkinter as ctk
from tkinter import filedialog
import shutil
import sys
import os
import threading
import subprocess
import time

class VocalApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("MDX-Net AI Extractor")
        self.geometry("620x850")
        ctk.set_appearance_mode("dark")
        
        self.label = ctk.CTkLabel(self, text="AI Vocal Extractor (MDX-V2 Voc-FT)", font=("Arial", 24, "bold"))
        self.label.pack(pady=(30, 20))

        self.selection_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.selection_frame.pack(fill="x", padx=40, pady=10)
        self.selection_frame.grid_columnconfigure(0, weight=1, uniform="group1")
        self.selection_frame.grid_columnconfigure(1, weight=1, uniform="group1")

        self.btn_input = ctk.CTkButton(self.selection_frame, text="Select Song (.wav)", command=self.select_input)
        self.btn_input.grid(row=0, column=0, padx=20, pady=(5, 2))
        self.btn_output = ctk.CTkButton(self.selection_frame, text="Select Output Folder", command=self.select_output)
        self.btn_output.grid(row=0, column=1, padx=20, pady=(5, 2))

        self.input_display = ctk.CTkLabel(self.selection_frame, text="No file selected", text_color="gray", wraplength=200)
        self.input_display.grid(row=1, column=0, padx=10, pady=(0, 10), sticky="n")
        self.output_display = ctk.CTkLabel(self.selection_frame, text="No folder selected", text_color="gray", wraplength=200)
        self.output_display.grid(row=1, column=1, padx=10, pady=(0, 10), sticky="n")

        self.options_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.options_frame.pack(fill="x", padx=40)
        self.options_frame.grid_columnconfigure((0, 1), weight=1)

        self.mode_var = ctk.StringVar(value="Vocals + Instrumental")
        #self.mode_dropdown = ctk.CTkOptionMenu(self.options_frame, values=["Vocals + Instrumental", "All Stems (4 Stems)"], variable=self.mode_var)
        self.mode_dropdown = ctk.CTkOptionMenu(self.options_frame, values=["Vocals + Instrumental"], variable=self.mode_var)
        self.mode_dropdown.grid(row=0, column=0, padx=10, pady=5)

        self.hw_var = ctk.StringVar(value="cuda")
        self.hw_dropdown = ctk.CTkOptionMenu(self.options_frame, values=["cpu", "cuda"], variable=self.hw_var)
        self.hw_dropdown.grid(row=0, column=1, padx=10, pady=5)

        self.timer_label = ctk.CTkLabel(self, text="00:00.0", font=("Consolas", 24, "bold"), text_color="white")
        self.timer_label.pack(pady=10)

        self.progress = ctk.CTkProgressBar(self, width=400)
        self.progress.set(0)
        self.progress.pack(pady=10)
        
        self.status = ctk.CTkLabel(self, text="WAITING", font=("Arial", 16, "bold"), text_color="gray")
        self.status.pack(pady=5)

        self.btn_run = ctk.CTkButton(self, text="START EXTRACTION", font=("Arial", 28, "bold"), height=80, width=350, command=self.start_thread)
        self.btn_run.pack(pady=15)

        self.terminal_label = ctk.CTkLabel(self, text="Terminal Output", font=("Arial", 12, "bold"))
        self.terminal_label.pack(pady=(10, 0))
        
        self.terminal = ctk.CTkTextbox(self, width=540, height=180, font=("Consolas", 12), fg_color="#1a1a1a", text_color="white")
        self.terminal.pack(padx=20, pady=(0, 20))
        self.terminal.configure(state="disabled")

        self.start_time = 0
        self.running = False

    def write_to_terminal(self, text):
        self.terminal.configure(state="normal")
        if any(err in text.upper() for err in ["ERROR", "INVALID", "FAILED", "FIX"]):
            self.terminal.insert("end", text + "\n", "error_style")
            self.terminal.tag_config("error_style", foreground="#FF4444")
        else:
            self.terminal.insert("end", text + "\n")
        self.terminal.see("end")
        self.terminal.configure(state="disabled")

    def select_input(self):
        file_path = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
        if file_path:
            self.input_path = file_path
            self.input_display.configure(text=os.path.basename(file_path), text_color="white")

    def select_output(self):
        folder = filedialog.askdirectory()
        if folder:
            self.output_dir = folder
            self.output_display.configure(text=folder, text_color="white")

    def update_timer(self):
        if self.running:
            elapsed = time.time() - self.start_time
            mins, secs = divmod(elapsed, 60)
            self.timer_label.configure(text=f"{int(mins):02}:{secs:04.1f}")
            self.after(100, self.update_timer)

    def start_thread(self):
        if not hasattr(self, 'input_path') or not hasattr(self, 'output_dir'):
            self.status.configure(text="SELECT FILES FIRST!", text_color="orange")
            return
        self.btn_run.configure(state="disabled")
        self.status.configure(text="PROCESSING...", text_color="yellow")
        self.terminal.configure(state="normal")
        self.terminal.delete("1.0", "end")
        self.terminal.configure(state="disabled")
        self.progress.set(0)
        self.start_time = time.time()
        self.running = True
        self.update_timer()
        threading.Thread(target=self.run_process, daemon=True).start()

    def run_process(self):
        try:
            base_name = os.path.splitext(os.path.basename(self.input_path))[0]
            cwd = os.getcwd()
            input_dir = os.path.join(cwd, "data", "test", "job")
            output_dir = os.path.join(cwd, "results", "job")
            os.makedirs(input_dir, exist_ok=True)
            os.makedirs(output_dir, exist_ok=True)
            shutil.copy(self.input_path, os.path.join(input_dir, "mixture.wav"))

            cmd = [sys.executable, "predict_blend.py", "--mode", self.mode_var.get(), "--device", self.hw_var.get()]
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, creationflags=subprocess.CREATE_NO_WINDOW)

            is_actually_done = False
            for line in process.stdout:
                if line.strip():
                    clean_line = line.strip()
                    self.after(0, lambda l=clean_line: self.write_to_terminal(l))
                    if "Successfully completed" in clean_line:
                        is_actually_done = True
                    if any(err in clean_line.upper() for err in ["ERROR", "INVALID", "FIX"]):
                        is_actually_done = False

            process.wait()
            self.running = False

            if is_actually_done:
                stems = ["vocals", "other", "bass", "drums"] if self.mode_var.get() == "All Stems (4 Stems)" else ["vocals", "other"]
                for stem in stems:
                    src = os.path.join(output_dir, f"{stem}.wav")
                    if os.path.exists(src):
                        shutil.copy(src, os.path.join(self.output_dir, f"{base_name}_{stem}.wav"))
                self.after(0, lambda: self.status.configure(text="SUCCESS!", text_color="green"))
                self.after(0, lambda: self.progress.set(1.0))
                os.startfile(self.output_dir)
            else:
                self.after(0, lambda: self.status.configure(text="FAILED", text_color="red"))
        except Exception as e:
            self.running = False
            self.after(0, lambda: self.status.configure(text="FAILED", text_color="red"))
            self.after(0, lambda: self.write_to_terminal(f"CRITICAL ERROR: {str(e)}"))
        finally:
            self.after(0, lambda: self.btn_run.configure(state="normal"))

if __name__ == "__main__":
    app = VocalApp()
    app.mainloop()