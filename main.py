import os, glob
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.textinput import TextInput
from kivy.uix.button import Button
from kivy.uix.label import Label

class ChattagApp(App):
    def build(self):
        layout = BoxLayout(orientation='vertical', padding=15, spacing=15)
        self.output = Label(text='Chattag AI загружен.\nНапишите запрос ниже:', size_hint=(1, 0.7), halign='center')
        self.input = TextInput(hint_text='Введите текст для ИИ...', multiline=False, size_hint=(1, 0.15))
        btn = Button(text='Отправить в Chattag', size_hint=(1, 0.15), background_color=(0.2, 0.6, 1, 1))
        btn.bind(on_press=self.ask_ai)
        
        layout.add_widget(self.output)
        layout.add_widget(self.input)
        layout.add_widget(btn)
        return layout

    def ask_ai(self, instance):
        query = self.input.text.strip()
        if not query:
            return
        try:
            import maxpro
            self.output.text = f'Запрос: {query}\n\nДвижок MAX PRO AI (Chattag) активен!'
        except Exception as e:
            self.output.text = f'Ошибка движка: {e}'
        self.input.text = ''

if __name__ == '__main__':
    ChattagApp().run()
