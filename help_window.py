"""Help window: a section list on the left, the selected section on the right."""

import customtkinter as ctk

from help_content import HELP, LANGUAGES, WINDOW_TITLES

NOTE_COLOR = ("#e3ecf8", "#243447")
SELECTED_COLOR = ("#c9daf2", "#1f538d")
NAV_WIDTH = 230
TEXT_WIDTH = 590


class HelpWindow(ctk.CTkToplevel):
    def __init__(self, master, language, on_language_change):
        super().__init__(master)
        self.geometry("980x700")
        self.minsize(980, 420)
        self.resizable(False, True)
        self.language = language if language in HELP else "en"
        self.on_language_change = on_language_change
        self.section = 0
        self.content = None

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(14, 8))
        self.heading = ctk.CTkLabel(header, font=ctk.CTkFont(size=18, weight="bold"), anchor="w")
        self.heading.pack(side="left")
        self.language_switch = ctk.CTkSegmentedButton(header, values=list(LANGUAGES.values()), command=self.set_language)
        self.language_switch.set(LANGUAGES[self.language])
        self.language_switch.pack(side="right")

        self.nav = ctk.CTkScrollableFrame(self, width=NAV_WIDTH)
        self.nav.grid(row=1, column=0, sticky="ns", padx=(16, 8), pady=(0, 16))
        self.nav_buttons = []
        for index in range(len(HELP[self.language])):
            button = ctk.CTkButton(self.nav, anchor="w", height=30, text_color=("gray10", "gray90"), command=lambda i=index: self.show_section(i))
            button.pack(fill="x", pady=1)
            self.nav_buttons.append(button)

        self.render()
        self.after(150, self.bring_to_front)

    def bring_to_front(self):
        self.lift()
        self.focus()

    def set_language(self, label):
        self.language = next(code for code, name in LANGUAGES.items() if name == label)
        self.on_language_change(self.language)
        self.render()

    def show_section(self, index):
        self.section = index
        self.render()

    def render(self):
        sections = HELP[self.language]
        self.title(WINDOW_TITLES[self.language])
        self.heading.configure(text=WINDOW_TITLES[self.language])
        for index, (button, section) in enumerate(zip(self.nav_buttons, sections)):
            button.configure(text=section["title"], fg_color=SELECTED_COLOR if index == self.section else "transparent")

        # A fresh frame per section starts scrolled to the top.
        if self.content:
            self.content.destroy()
        self.content = ctk.CTkScrollableFrame(self)
        self.content.grid(row=1, column=1, sticky="nsew", padx=(8, 16), pady=(0, 16))
        section = sections[self.section]
        self.add_text(section["title"], size=20, weight="bold", pady=(8, 10))
        for block in section["blocks"]:
            kind = block[0]
            if kind == "h":
                self.add_text(block[1], size=15, weight="bold", pady=(16, 4))
            elif kind == "p":
                self.add_text(block[1], pady=(0, 8))
            elif kind == "bullet":
                line = ctk.CTkFrame(self.content, fg_color="transparent")
                line.pack(fill="x", padx=(18, 12), pady=(0, 5))
                ctk.CTkLabel(line, text="•", width=16, font=ctk.CTkFont(size=13)).pack(side="left", anchor="n")
                ctk.CTkLabel(line, text=block[1], font=ctk.CTkFont(size=13), wraplength=TEXT_WIDTH - 34, justify="left", anchor="w").pack(side="left", fill="x", expand=True)
            elif kind == "term":
                self.add_text(block[1], weight="bold", pady=(6, 0))
                self.add_text(block[2], pady=(0, 6), indent=14, width=TEXT_WIDTH - 14)
            elif kind == "note":
                box = ctk.CTkFrame(self.content, fg_color=NOTE_COLOR)
                box.pack(fill="x", padx=12, pady=(10, 8))
                ctk.CTkLabel(box, text=block[1], font=ctk.CTkFont(size=13), wraplength=TEXT_WIDTH - 28, justify="left", anchor="w").pack(fill="x", padx=14, pady=10)

    def add_text(self, text, size=13, weight="normal", pady=(0, 6), indent=0, width=TEXT_WIDTH):
        label = ctk.CTkLabel(self.content, text=text, font=ctk.CTkFont(size=size, weight=weight), wraplength=width, justify="left", anchor="w")
        label.pack(fill="x", padx=(12 + indent, 12), pady=pady)
