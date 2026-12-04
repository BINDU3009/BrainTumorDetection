import sqlite3
import hashlib
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
from PIL import Image, ImageTk


# =========================================================
# DATABASE FUNCTIONS
# =========================================================

def init_db():
    try:
        conn = sqlite3.connect("users.db")
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password TEXT NOT NULL
            )
        """)

        conn.commit()
        conn.close()

    except Exception as db_err:
        print(f"Database Engine Failure: {db_err}")


def hash_password(password):
    return hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()


def register_user(username, password):

    if not username or not password:
        return False, "Fields cannot be empty!"

    hashed_pw = hash_password(password)

    try:
        conn = sqlite3.connect("users.db")
        cursor = conn.cursor()

        cursor.execute(
            "INSERT INTO users (username, password) VALUES (?, ?)",
            (username, hashed_pw)
        )

        conn.commit()
        conn.close()

        return True, "Registration successful!"

    except sqlite3.IntegrityError:
        return False, "Username already taken!"

    except Exception as e:
        return False, f"Database Write Error: {e}"


def login_user(username, password):

    if not username or not password:
        return False

    hashed_pw = hash_password(password)

    try:
        conn = sqlite3.connect("users.db")
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT * FROM users
            WHERE username = ? AND password = ?
            """,
            (username, hashed_pw)
        )

        row = cursor.fetchone()

        conn.close()

        return row is not None

    except Exception as e:
        print(f"Authentication Error: {e}")
        return False


# =========================================================
# MAIN APPLICATION
# =========================================================

class TumorDetectionApp:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "Brain Tumour Segmentation & Feature Extraction System"
        )

        self.root.geometry("500x450")

        self.root.configure(
            bg="#f3f4f6"
        )

        # Bring window to front
        self.root.lift()
        self.root.attributes("-topmost", True)

        self.root.after(
            800,
            lambda: self.root.attributes("-topmost", False)
        )

        # Initialize database
        init_db()

        # Show login screen
        self.show_login_screen()

    # =====================================================
    # CLEAR SCREEN
    # =====================================================

    def clear_screen(self):

        for widget in self.root.winfo_children():
            widget.destroy()

    # =====================================================
    # LOGIN SCREEN
    # =====================================================

    def show_login_screen(self):

        self.clear_screen()

        self.root.geometry("500x450")

        tk.Label(
            self.root,
            text="🧠 Brain Tumor Detection Portal Login",
            font=("Arial", 18, "bold"),
            bg="#f3f4f6",
            fg="#1e3a8a"
        ).pack(pady=30)

        tk.Label(
            self.root,
            text="Username:",
            font=("Arial", 11),
            bg="#f3f4f6"
        ).pack(anchor="w", padx=100)

        self.ent_user = tk.Entry(
            self.root,
            font=("Arial", 11),
            width=30
        )

        self.ent_user.pack(pady=5)

        tk.Label(
            self.root,
            text="Password:",
            font=("Arial", 11),
            bg="#f3f4f6"
        ).pack(anchor="w", padx=100)

        self.ent_pass = tk.Entry(
            self.root,
            font=("Arial", 11),
            width=30,
            show="*"
        )

        self.ent_pass.pack(pady=5)

        tk.Button(
            self.root,
            text="Login",
            font=("Arial", 11, "bold"),
            bg="#2563eb",
            fg="white",
            width=25,
            pady=6,
            bd=0,
            command=self.handle_login,
            cursor="hand2"
        ).pack(pady=20)

        tk.Label(
            self.root,
            text="Don't have an account?",
            font=("Arial", 10),
            bg="#f3f4f6"
        ).pack()

        tk.Button(
            self.root,
            text="Create New Account",
            font=("Arial", 10, "underline"),
            fg="#2563eb",
            bg="#f3f4f6",
            bd=0,
            activebackground="#f3f4f6",
            command=self.show_register_screen,
            cursor="hand2"
        ).pack()

    # =====================================================
    # LOGIN HANDLER
    # =====================================================

    def handle_login(self):

        username = self.ent_user.get().strip()
        password = self.ent_pass.get().strip()

        if login_user(username, password):

            messagebox.showinfo(
                "Access Granted",
                f"Authentication successful.\nWelcome, {username}!"
            )

            self.show_dashboard_screen()

        else:

            messagebox.showerror(
                "Access Denied",
                "Invalid username or password."
            )

    # =====================================================
    # REGISTRATION SCREEN
    # =====================================================

    def show_register_screen(self):

        self.clear_screen()

        self.root.geometry("500x450")

        tk.Label(
            self.root,
            text="📝 Create Account",
            font=("Arial", 18, "bold"),
            bg="#f3f4f6",
            fg="#1e3a8a"
        ).pack(pady=30)

        tk.Label(
            self.root,
            text="Choose Username:",
            font=("Arial", 11),
            bg="#f3f4f6"
        ).pack(anchor="w", padx=100)

        self.ent_reg_user = tk.Entry(
            self.root,
            font=("Arial", 11),
            width=30
        )

        self.ent_reg_user.pack(pady=5)

        tk.Label(
            self.root,
            text="Choose Password:",
            font=("Arial", 11),
            bg="#f3f4f6"
        ).pack(anchor="w", padx=100)

        self.ent_reg_pass = tk.Entry(
            self.root,
            font=("Arial", 11),
            width=30,
            show="*"
        )

        self.ent_reg_pass.pack(pady=5)

        tk.Button(
            self.root,
            text="Register System User",
            font=("Arial", 11, "bold"),
            bg="#10b981",
            fg="white",
            width=25,
            pady=6,
            bd=0,
            command=self.handle_registration,
            cursor="hand2"
        ).pack(pady=20)

        tk.Button(
            self.root,
            text="Back to Login",
            font=("Arial", 10, "underline"),
            fg="#2563eb",
            bg="#f3f4f6",
            bd=0,
            activebackground="#f3f4f6",
            command=self.show_login_screen,
            cursor="hand2"
        ).pack()

    # =====================================================
    # REGISTRATION HANDLER
    # =====================================================

    def handle_registration(self):

        username = self.ent_reg_user.get().strip()
        password = self.ent_reg_pass.get().strip()

        success, msg = register_user(
            username,
            password
        )

        if success:

            messagebox.showinfo(
                "Success",
                msg
            )

            self.show_login_screen()

        else:

            messagebox.showerror(
                "Error",
                msg
            )

    # =====================================================
    # DASHBOARD SCREEN
    # =====================================================

    def show_dashboard_screen(self):

        self.clear_screen()

        self.root.geometry("980x700")

        # ---------------- TOP BAR ----------------

        top_bar = tk.Frame(
            self.root,
            bg="#f3f4f6"
        )

        top_bar.pack(
            fill="x",
            padx=25,
            pady=5
        )

        tk.Button(
            top_bar,
            text="🚪 Logout",
            font=("Arial", 9, "bold"),
            bg="#ef4444",
            fg="white",
            bd=0,
            padx=10,
            pady=2,
            command=self.show_login_screen,
            cursor="hand2"
        ).pack(side="right")

        # ---------------- TITLE ----------------

        tk.Label(
            self.root,
            text="🧠 Brain Tumour Detection Dashboard",
            font=("Arial", 18, "bold"),
            bg="#f3f4f6",
            fg="#111827"
        ).pack(pady=5)

        # ---------------- UPLOAD BUTTON ----------------

        tk.Button(
            self.root,
            text="📂 Upload Brain MRI Scan",
            font=("Arial", 12, "bold"),
            command=self.upload_image,
            bg="#2563eb",
            fg="white",
            activebackground="#1d4ed8",
            padx=15,
            pady=8,
            bd=0,
            cursor="hand2"
        ).pack(pady=5)

        # ---------------- IMAGE DISPLAY FRAME ----------------

        self.display_frame = tk.Frame(
            self.root,
            bg="#f3f4f6"
        )

        self.display_frame.pack(
            pady=15
        )

        # Original image title

        tk.Label(
            self.display_frame,
            text="Original MRI Scan",
            font=("Arial", 11, "bold"),
            bg="#f3f4f6",
            fg="#4b5563"
        ).grid(
            row=0,
            column=0,
            pady=2
        )

        # Original image

        self.lbl_orig = tk.Label(
            self.display_frame,
            text="[ No Image Loaded ]",
            bg="#e5e7eb",
            font=("Arial", 10),
            width=38,
            height=14,
            relief="solid",
            bd=1
        )

        self.lbl_orig.grid(
            row=1,
            column=0,
            padx=25
        )

        # Tumour image title

        tk.Label(
            self.display_frame,
            text="Tumour Segmentation Result",
            font=("Arial", 11, "bold"),
            bg="#f3f4f6",
            fg="#4b5563"
        ).grid(
            row=0,
            column=1,
            pady=2
        )

        # Tumour image

        self.lbl_mask = tk.Label(
            self.display_frame,
            text="[ Mask Pending Upload ]",
            bg="#e5e7eb",
            font=("Arial", 10),
            width=38,
            height=14,
            relief="solid",
            bd=1
        )

        self.lbl_mask.grid(
            row=1,
            column=1,
            padx=25
        )

        # ---------------- FEATURE FRAME ----------------

        self.metrics_frame = tk.LabelFrame(
            self.root,
            text=" 📊 EXTRACTED TUMOUR FEATURES ",
            font=("Arial", 12, "bold"),
            bg="white",
            fg="#1e3a8a",
            padx=20,
            pady=15,
            relief="groove",
            bd=2
        )

        self.metrics_frame.pack(
            fill="x",
            padx=45,
            pady=10
        )

        # Left metrics

        self.lbl_metrics_left = tk.Label(
            self.metrics_frame,
            text="Tumour Area: ---\n\nTumour Perimeter: ---",
            font=("Arial", 11, "bold"),
            bg="white",
            fg="#374151",
            justify="left"
        )

        self.lbl_metrics_left.grid(
            row=0,
            column=0,
            padx=45,
            sticky="w"
        )

        # Middle metrics

        self.lbl_metrics_mid = tk.Label(
            self.metrics_frame,
            text="Tumour Width: ---\n\nTumour Height: ---",
            font=("Arial", 11, "bold"),
            bg="white",
            fg="#374151",
            justify="left"
        )

        self.lbl_metrics_mid.grid(
            row=0,
            column=1,
            padx=45,
            sticky="w"
        )

        # Right metrics

        self.lbl_metrics_right = tk.Label(
            self.metrics_frame,
            text="Center Position: ---\n\nBrain Occupancy: ---",
            font=("Arial", 11, "bold"),
            bg="white",
            fg="#374151",
            justify="left"
        )

        self.lbl_metrics_right.grid(
            row=0,
            column=2,
            padx=45,
            sticky="w"
        )

    # =====================================================
    # IMAGE UPLOAD AND SEGMENTATION
    # =====================================================

    def upload_image(self):

        file_path = filedialog.askopenfilename(
            title="Select Brain MRI Image",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png"),
                ("JPG Files", "*.jpg"),
                ("JPEG Files", "*.jpeg"),
                ("PNG Files", "*.png")
            ]
        )

        if not file_path:
            return

        # Read image

        img_gray = cv2.imread(
            file_path,
            cv2.IMREAD_GRAYSCALE
        )

        img_color = cv2.imread(
            file_path,
            cv2.IMREAD_COLOR
        )

        # Check image

        if img_gray is None or img_color is None:

            messagebox.showerror(
                "Image Error",
                "Unable to read the selected image."
            )

            return

        # =================================================
        # PREPROCESSING
        # =================================================

        # Remove noise

        blurred = cv2.GaussianBlur(
            img_gray,
            (5, 5),
            0
        )

        # =================================================
        # THRESHOLDING
        # =================================================

        _, binary_mask = cv2.threshold(
            blurred,
            127,
            255,
            cv2.THRESH_BINARY
        )

        # =================================================
        # MORPHOLOGICAL OPERATIONS
        # =================================================

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (5, 5)
        )

        binary_mask = cv2.morphologyEx(
            binary_mask,
            cv2.MORPH_OPEN,
            kernel
        )

        binary_mask = cv2.morphologyEx(
            binary_mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        # =================================================
        # FIND CONTOURS
        # =================================================

        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) > 0:

            # Select largest contour

            largest_contour = max(
                contours,
                key=cv2.contourArea
            )

            area = cv2.contourArea(
                largest_contour
            )

            # Ignore extremely small regions

            if area > 50:

                perimeter = cv2.arcLength(
                    largest_contour,
                    True
                )

                x, y, w, h = cv2.boundingRect(
                    largest_contour
                )

                center_x = x + w // 2
                center_y = y + h // 2

                img_h, img_w = img_gray.shape

                tumor_percentage = (
                    area / (img_h * img_w)
                ) * 100

                # -----------------------------------------
                # DRAW SEGMENTATION RESULT
                # -----------------------------------------

                result_image = img_color.copy()

                # Draw contour

                cv2.drawContours(
                    result_image,
                    [largest_contour],
                    -1,
                    (0, 0, 255),
                    2
                )

                # Draw bounding rectangle

                cv2.rectangle(
                    result_image,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                # Draw center

                cv2.circle(
                    result_image,
                    (center_x, center_y),
                    6,
                    (255, 0, 0),
                    -1
                )

                # -----------------------------------------
                # UPDATE FEATURES
                # -----------------------------------------

                self.lbl_metrics_left.config(
                    text=
                    f"Tumour Area: {area:.1f} pixels\n\n"
                    f"Tumour Perimeter: {perimeter:.1f} pixels"
                )

                self.lbl_metrics_mid.config(
                    text=
                    f"Tumour Width: {w} pixels\n\n"
                    f"Tumour Height: {h} pixels"
                )

                self.lbl_metrics_right.config(
                    text=
                    f"Center Position: "
                    f"({center_x}, {center_y})\n\n"
                    f"Brain Occupancy: "
                    f"{tumor_percentage:.2f}%"
                )

            else:

                result_image = img_color.copy()

                self.lbl_metrics_left.config(
                    text=
                    "No significant region found.\n\n"
                    "Tumour Perimeter: ---"
                )

                self.lbl_metrics_mid.config(
                    text=
                    "Tumour Width: ---\n\n"
                    "Tumour Height: ---"
                )

                self.lbl_metrics_right.config(
                    text=
                    "Center Position: ---\n\n"
                    "Brain Occupancy: 0.00%"
                )

        else:

            result_image = img_color.copy()

            self.lbl_metrics_left.config(
                text=
                "No tumour region found.\n\n"
                "Tumour Perimeter: ---"
            )

            self.lbl_metrics_mid.config(
                text=
                "Tumour Width: ---\n\n"
                "Tumour Height: ---"
            )

            self.lbl_metrics_right.config(
                text=
                "Center Position: ---\n\n"
                "Brain Occupancy: 0.00%"
            )

        # =================================================
        # DISPLAY ORIGINAL IMAGE
        # =================================================

        try:

            original_image = cv2.imread(
                file_path,
                cv2.IMREAD_COLOR
            )

            original_resize = cv2.resize(
                original_image,
                (300, 300)
            )

            result_resize = cv2.resize(
                result_image,
                (300, 300)
            )

            # Convert BGR to RGB

            original_rgb = cv2.cvtColor(
                original_resize,
                cv2.COLOR_BGR2RGB
            )

            result_rgb = cv2.cvtColor(
                result_resize,
                cv2.COLOR_BGR2RGB
            )

            # Convert to PIL

            original_pil = Image.fromarray(
                original_rgb
            )

            result_pil = Image.fromarray(
                result_rgb
            )

            # Convert to Tkinter images

            self.tk_img_orig = ImageTk.PhotoImage(
                original_pil
            )

            self.tk_img_mask = ImageTk.PhotoImage(
                result_pil
            )

            # Display

            self.lbl_orig.config(
                image=self.tk_img_orig,
                text="",
                width=300,
                height=300
            )

            self.lbl_mask.config(
                image=self.tk_img_mask,
                text="",
                width=300,
                height=300
            )

        except Exception as display_err:

            messagebox.showerror(
                "Display Error",
                f"Unable to display image:\n{display_err}"
            )


# =========================================================
# PROGRAM START
# =========================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = TumorDetectionApp(
        root
    )

    root.mainloop()