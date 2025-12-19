#API: AIzaSyD_tGDqZbTEl-NFT-JLWzW1jmD196tY68U

import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import os
import logging
from datetime import datetime
import cv2
from sklearn.model_selection import train_test_split
import pickle
import hashlib
import json
import joblib
from pathlib import Path
import requests
from bs4 import BeautifulSoup
import urllib.parse
import webbrowser
import time
import re
import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from urllib.parse import quote, urlparse
import undetected_chromedriver as uc

# Настройка логирования
logging.basicConfig(filename='log_gui.txt', level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

# Константы
IMG_SIZE_CNN = (128, 128)
IMG_SIZE_CLASSIC = (640, 640)
BATCH_SIZE = 32
EPOCHS = 12
MODEL_CACHE_DIR = "./model_cache"
MODEL_INFO_FILE = "./model_info.json"

# Путь к датасету (замените на ваш путь)
DATASET_DIR = "./train"  # ИЗМЕНИТЕ НА РЕАЛЬНЫЙ ПУТЬ

headers = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/123.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ru,en;q=0.9",
    "Referer": "https://www.google.com/",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Ch-Ua": '"Chromium";v="123", "Not(A:Brand";v="24"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": '"Windows"'
}

class VisualSearchGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Визуальный поиск товаров")
        self.root.geometry("1600x900")

        self.google_api_key = "AIzaSyD_tGDqZbTEl-NFT-JLWzW1jmD196tY68U"  # Замените на свой API ключ
        self.google_cse_id = "37d2c016496ee47cf"  # Замените на свой Search Engine ID
        self.load_api_keys()
        
        # Создаем директорию для кеша
        Path(MODEL_CACHE_DIR).mkdir(exist_ok=True)
        
        # Модель и данные
        self.cnn_model = None
        self.feature_model = None
        self.dataset_features = None
        self.dataset_paths = None
        self.dataset_labels = None
        self.class_names = None
        
        # Переменные для кеширования
        self.model_hash = None
        self.dataset_hash = None
        
        # Текущее изображение
        self.current_image = None
        self.current_image_path = None
        
        # Кеш онлайн-результатов
        self.online_results_cache = {}
        # self.browser = self.create_stealth_browser()
        
        # Инициализация UI
        self.setup_ui()
        
        # Загрузка/обучение модели с кешированием
        self.initialize_model()

    
    def get_dataset_hash(self, dataset_dir):
        """Вычисляет хеш датасета для проверки изменений"""
        hash_obj = hashlib.md5()
        
        # Собираем информацию о файлах
        file_info = []
        for root_dir, dirs, files in os.walk(dataset_dir):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    filepath = os.path.join(root_dir, file)
                    stat = os.stat(filepath)
                    file_info.append(f"{filepath}:{stat.st_size}:{stat.st_mtime}")
        
        # Сортируем для консистентности
        file_info.sort()
        
        # Вычисляем хеш
        for info in file_info:
            hash_obj.update(info.encode())
        
        return hash_obj.hexdigest()
    
    def get_model_hash(self):
        """Генерирует уникальный хеш для конфигурации модели"""
        config = {
            "img_size": IMG_SIZE_CNN,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "model_architecture": "custom_cnn_v1"
        }
        
        hash_obj = hashlib.md5(json.dumps(config, sort_keys=True).encode())
        return hash_obj.hexdigest()
    
    def save_model_cache(self, model, feature_model, dataset_hash, model_hash):
        """Сохраняет модель и метаданные в кеш"""
        try:
            # Сохраняем модель в формате H5
            model_path = os.path.join(MODEL_CACHE_DIR, f"model_{model_hash}.h5")
            feature_model_path = os.path.join(MODEL_CACHE_DIR, f"feature_model_{model_hash}.h5")
            
            model.save(model_path)
            feature_model.save(feature_model_path)
            
            # Сохраняем метаданные
            metadata = {
                "dataset_hash": dataset_hash,
                "model_hash": model_hash,
                "class_names": self.class_names.tolist() if hasattr(self.class_names, 'tolist') else list(self.class_names),
                "img_size": IMG_SIZE_CNN,
                "created_at": datetime.now().isoformat()
            }
            
            with open(MODEL_INFO_FILE, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logging.info(f"Модель сохранена в кеш: {model_path}")
            return True
            
        except Exception as e:
            logging.error(f"Ошибка сохранения модели в кеш: {e}")
            return False
    
    def load_model_cache(self):
        """Загружает модель из кеша, если возможно"""
        try:
            if not os.path.exists(MODEL_INFO_FILE):
                logging.info("Файл метаданных кеша не найден")
                return False
            
            # Загружаем метаданные
            with open(MODEL_INFO_FILE, 'r') as f:
                metadata = json.load(f)
            
            # Проверяем хеш датасета
            current_dataset_hash = self.get_dataset_hash(DATASET_DIR)
            if metadata["dataset_hash"] != current_dataset_hash:
                logging.info("Датасет изменился, требуется переобучение")
                return False
            
            # Проверяем хеш модели
            current_model_hash = self.get_model_hash()
            if metadata["model_hash"] != current_model_hash:
                logging.info("Конфигурация модели изменилась, требуется переобучение")
                return False
            
            # Загружаем модель
            model_path = os.path.join(MODEL_CACHE_DIR, f"model_{current_model_hash}.h5")
            feature_model_path = os.path.join(MODEL_CACHE_DIR, f"feature_model_{current_model_hash}.h5")
            
            if not (os.path.exists(model_path) and os.path.exists(feature_model_path)):
                logging.info("Файлы модели не найдены в кеше")
                return False
            
            # Загружаем модели
            self.cnn_model = tf.keras.models.load_model(model_path)
            self.feature_model = tf.keras.models.load_model(feature_model_path)
            
            # Восстанавливаем class_names
            self.class_names = np.array(metadata["class_names"])
            
            # Загружаем признаки из кеша, если есть
            if self.load_cached_features(current_dataset_hash, current_model_hash):
                logging.info("Признаки загружены из кеша")
            else:
                logging.info("Признаки не найдены в кеше, требуется извлечение")
            
            self.model_hash = current_model_hash
            self.dataset_hash = current_dataset_hash
            
            logging.info(f"Модель загружена из кеша: {model_path}")
            return True
            
        except Exception as e:
            logging.error(f"Ошибка загрузки модели из кеша: {e}")
            return False
    
    def save_features_cache(self, features, paths, labels, dataset_hash, model_hash):
        """Сохраняет извлеченные признаки в кеш"""
        try:
            cache_data = {
                "features": features,
                "paths": paths,
                "labels": labels,
                "dataset_hash": dataset_hash,
                "model_hash": model_hash,
                "created_at": datetime.now().isoformat()
            }
            
            # Используем joblib для эффективного сохранения больших массивов
            cache_file = os.path.join(MODEL_CACHE_DIR, f"features_{dataset_hash}_{model_hash}.joblib")
            joblib.dump(cache_data, cache_file, compress=3)
            
            logging.info(f"Признаки сохранены в кеш: {cache_file}")
            return True
            
        except Exception as e:
            logging.error(f"Ошибка сохранения признаков в кеш: {e}")
            return False
    
    def load_cached_features(self, dataset_hash, model_hash):
        """Загружает извлеченные признаки из кеша"""
        try:
            cache_file = os.path.join(MODEL_CACHE_DIR, f"features_{dataset_hash}_{model_hash}.joblib")
            
            if not os.path.exists(cache_file):
                logging.info("Файл кеша признаков не найден")
                return False
            
            # Загружаем данные
            cache_data = joblib.load(cache_file)
            
            # Проверяем хеши
            if cache_data["dataset_hash"] != dataset_hash or cache_data["model_hash"] != model_hash:
                logging.info("Хеши не совпадают, требуется переизвлечение признаков")
                return False
            
            # Проверяем размерность
            if len(cache_data["paths"]) != len(self.dataset_paths):
                logging.info("Количество путей не совпадает, требуется переизвлечение")
                return False
            
            # Восстанавливаем данные
            self.dataset_features = cache_data["features"]
            self.dataset_paths = cache_data["paths"]
            self.dataset_labels = cache_data["labels"]
            
            logging.info(f"Загружено {len(self.dataset_features)} признаков из кеша")
            return True
            
        except Exception as e:
            logging.error(f"Ошибка загрузки признаков из кеша: {e}")
            return False
    
    # Утилиты: список файлов и метки
    def get_image_paths_and_labels(self, root_dir):
        """Получение путей к изображениям и меток классов"""
        class_names = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        paths = []
        labels = []
        for cls in class_names:
            cls_dir = os.path.join(root_dir, cls)
            for f in os.listdir(cls_dir):
                if f.lower().endswith(('.jpg','.jpeg','.png')):
                    paths.append(os.path.join(cls_dir, f))
                    labels.append(cls)
        return np.array(paths), np.array(labels), class_names
    
    # Функции загрузки и ресайза (быстро через OpenCV)
    def load_and_resize(self, path, size=IMG_SIZE_CLASSIC):
        """Загрузка и изменение размера изображения через OpenCV"""
        img = cv2.imread(path)
        if img is None:
            raise RuntimeError(f'Cannot read: {path}')
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        return img
    
    def setup_ui(self):
        """Создание интерфейса"""
        # Левая панель - загрузка изображения
        left_frame = tk.Frame(self.root, width=400, height=700, bg='#f0f0f0')
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=10, pady=10)
        left_frame.pack_propagate(False)

        # Добавьте раздел для настройки API
        tk.Label(left_frame, text="Настройки API", 
                font=("Arial", 12, "bold"), bg='#f0f0f0').pack(pady=(20, 5))
        
        # Поле для Google API ключа
        tk.Label(left_frame, text="Google API Key:", 
                font=("Arial", 10), bg='#f0f0f0').pack(anchor=tk.W, padx=20)
        self.google_api_var = tk.StringVar(value=self.google_api_key)
        google_api_entry = tk.Entry(left_frame, textvariable=self.google_api_var, 
                                width=35, font=("Arial", 9), show="*")
        google_api_entry.pack(padx=20, pady=(0, 10), fill=tk.X)
        
        # Поле для Search Engine ID
        tk.Label(left_frame, text="Search Engine ID:", 
                font=("Arial", 10), bg='#f0f0f0').pack(anchor=tk.W, padx=20)
        self.google_cse_var = tk.StringVar(value=self.google_cse_id)
        google_cse_entry = tk.Entry(left_frame, textvariable=self.google_cse_var, 
                                width=35, font=("Arial", 9), show="*")
        google_cse_entry.pack(padx=20, pady=(0, 10), fill=tk.X)
        
        # Кнопка сохранения настроек API
        tk.Button(left_frame, text="Сохранить API ключи", 
                command=self.save_api_keys, bg='#2196F3', fg='white',
                font=("Arial", 10)).pack(pady=5)
        
        # Правая панель - результаты
        right_frame = tk.Frame(self.root, width=800, height=700)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Заголовок
        tk.Label(left_frame, text="Визуальный поиск товаров", 
                font=("Arial", 16, "bold"), bg='#f0f0f0').pack(pady=20)
        
        # Область для изображения
        self.image_label = tk.Label(left_frame, bg='white', relief=tk.SUNKEN)
        self.image_label.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)
        
        # Кнопка загрузки
        tk.Button(left_frame, text="Загрузить изображение", 
                 command=self.load_image, bg='#4CAF50', fg='white',
                 font=("Arial", 12)).pack(pady=10)
        
        # Раздел онлайн-поиска
        tk.Label(left_frame, text="Онлайн-поиск", 
                font=("Arial", 12, "bold"), bg='#f0f0f0').pack(pady=(20, 5))
        
        # Выбор источников для поиска
        self.search_source_var = tk.StringVar(value="all")
        sources_frame = tk.Frame(left_frame, bg='#f0f0f0')
        sources_frame.pack(pady=5)
        
        # tk.Radiobutton(sources_frame, text="Все", 
        #               variable=self.search_source_var, value="all",
        #               bg='#f0f0f0').pack(side=tk.LEFT, padx=5)
        
        # Кнопки поиска
        self.search_btn = tk.Button(left_frame, text="Поиск в датасете", 
                                   command=self.search_similar, 
                                   bg='#2196F3', fg='white',
                                   font=("Arial", 12),
                                   state=tk.DISABLED)
        self.search_btn.pack(pady=5)
        
        self.online_search_btn = tk.Button(left_frame, 
                                          text="Поиск в интернете",
                                          command=self.search_online,
                                          bg='#FF9800', fg='white',
                                          font=("Arial", 12),
                                          state=tk.DISABLED)
        self.online_search_btn.pack(pady=5)
        
        # Поле для поискового запроса
        tk.Label(left_frame, text="Поисковый запрос:", 
                font=("Arial", 10), bg='#f0f0f0').pack(pady=(10, 0))
        self.search_query_var = tk.StringVar()
        tk.Entry(left_frame, textvariable=self.search_query_var, 
                width=40, font=("Arial", 10)).pack(pady=5)
        
        # Кнопка очистки кеша
        tk.Button(left_frame, text="Очистить кеш моделей", 
                 command=self.clear_cache, bg='#f44336', fg='white',
                 font=("Arial", 10)).pack(pady=10)
        
        # Информация о кеше
        self.cache_info_label = tk.Label(left_frame, text="", 
                                        bg='#f0f0f0', wraplength=350,
                                        font=("Arial", 9))
        self.cache_info_label.pack(pady=5)
        
        # Информация о загруженном изображении
        self.info_label = tk.Label(left_frame, text="Изображение не загружено", 
                                  bg='#f0f0f0', wraplength=350)
        self.info_label.pack(pady=10)
        
        # Создаем Notebook (вкладки) для результатов
        self.notebook = ttk.Notebook(right_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Вкладка для локальных результатов
        local_frame = tk.Frame(self.notebook)
        self.notebook.add(local_frame, text="Результаты из датасета")
        
        # Заголовок результатов
        tk.Label(local_frame, text="Результаты поиска", 
                font=("Arial", 16, "bold")).pack(pady=10)
        
        # Результат классификации
        self.result_label = tk.Label(local_frame, text="", 
                                    font=("Arial", 12), wraplength=750)
        self.result_label.pack(pady=10)
        
        # Похожие товары
        tk.Label(local_frame, text="Похожие товары:", 
                font=("Arial", 12, "bold")).pack(pady=(20, 5))
        
        # Создаем Treeview для отображения результатов
        columns = ("#", "Товар", "Класс", "Схожесть", "Путь")
        self.tree = ttk.Treeview(local_frame, columns=columns, show="headings", height=15)
        
        # Настройка колонок
        self.tree.heading("#", text="#")
        self.tree.heading("Товар", text="Товар")
        self.tree.heading("Класс", text="Класс")
        self.tree.heading("Схожесть", text="Схожесть")
        self.tree.heading("Путь", text="Путь к файлу")
        
        self.tree.column("#", width=50, anchor=tk.CENTER)
        self.tree.column("Товар", width=150)
        self.tree.column("Класс", width=100)
        self.tree.column("Схожесть", width=80, anchor=tk.CENTER)
        self.tree.column("Путь", width=300)
        
        # Добавляем scrollbar
        scrollbar = ttk.Scrollbar(local_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Вкладка для онлайн-результатов
        self.online_frame = tk.Frame(self.notebook)
        self.notebook.add(self.online_frame, text="Результаты из интернета")
        
        # Treeview для онлайн-результатов
        online_columns = ("#", "Товар", "Цена", "Магазин", "Рейтинг", "Ссылка")
        self.online_tree = ttk.Treeview(self.online_frame, 
                                       columns=online_columns, 
                                       show="headings",
                                       height=15)
        
        # Настройка колонок
        col_configs = [
            ("#", 50, tk.CENTER),
            ("Товар", 200),
            ("Цена", 100, tk.CENTER),
            ("Магазин", 100),
            ("Рейтинг", 80, tk.CENTER),
            ("Ссылка", 250)
        ]
        
        for col, width, *anchor in col_configs:
            self.online_tree.heading(col, text=col)
            self.online_tree.column(col, width=width, 
                                   anchor=anchor[0] if anchor else tk.W)
        
        # Scrollbar
        online_scrollbar = ttk.Scrollbar(self.online_frame, 
                                        orient=tk.VERTICAL, 
                                        command=self.online_tree.yview)
        self.online_tree.configure(yscrollcommand=online_scrollbar.set)
        
        self.online_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        online_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Кнопка открытия в браузере
        tk.Button(self.online_frame, text="Открыть в браузере",
                 command=self.open_selected_in_browser, bg='#4CAF50', fg='white',
                 font=("Arial", 11)).pack(pady=10)
        
        # Статус бар
        self.status_bar = tk.Label(self.root, text="Готово", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def save_api_keys(self):
        """Сохраняет API ключи"""
        self.google_api_key = self.google_api_var.get()
        self.google_cse_id = self.google_cse_var.get()
        
        # Можно сохранить в файл для постоянного хранения
        try:
            api_config = {
                'google_api_key': self.google_api_key,
                'google_cse_id': self.google_cse_id
            }
            
            with open('api_config.json', 'w') as f:
                json.dump(api_config, f)
            
            self.status_bar.config(text="API ключи сохранены!")
            print("API ключи сохранены")
            
        except Exception as e:
            self.status_bar.config(text=f"Ошибка сохранения: {e}")

    def load_api_keys(self):
        """Загружает API ключи из файла"""
        try:
            if os.path.exists('api_config.json'):
                with open('api_config.json', 'r') as f:
                    config = json.load(f)
                
                self.google_api_key = config.get('google_api_key', '')
                self.google_cse_id = config.get('google_cse_id', '')
                
                print("API ключи загружены из файла")
                
        except Exception as e:
            print(f"Ошибка загрузки API ключей: {e}")
    
    def initialize_model(self):
        """Инициализация модели с кешированием"""
        self.status_bar.config(text="Проверка кеша модели...")
        self.root.update()
        
        try:
            # Проверяем наличие датасета
            if not os.path.exists(DATASET_DIR):
                raise RuntimeError(f"Директория датасета не найдена: {DATASET_DIR}")
            
            # Загружаем информацию о датасете
            paths, labels, self.class_names = self.get_image_paths_and_labels(DATASET_DIR)
            
            if len(paths) == 0:
                raise RuntimeError('Датасет пуст или путь DATASET_DIR указан неверно')
            
            self.dataset_paths = paths
            self.dataset_labels = labels
            
            # Вычисляем хеши
            self.dataset_hash = self.get_dataset_hash(DATASET_DIR)
            self.model_hash = self.get_model_hash()
            
            # Пытаемся загрузить из кеша
            if self.load_model_cache():
                self.status_bar.config(
                    text=f"Модель загружена из кеша. Датсет: {len(paths)} изображений, "
                         f"{len(self.class_names)} классов"
                )
                self.update_cache_info()
                logging.info("Модель и признаки успешно загружены из кеша")
                return
            
            # Если кеш не найден или устарел, создаем новую модель
            self.status_bar.config(text="Создание и обучение модели...")
            self.root.update()
            
            # Разделение на тренировочную и тестовую выборки
            paths_train, paths_test, y_train, y_test = train_test_split(
                paths, labels, test_size=0.2, random_state=42, stratify=labels
            )
            
            # Преобразование меток в числовые
            label_to_idx = {label: idx for idx, label in enumerate(self.class_names)}
            y_train_num = np.array([label_to_idx[label] for label in y_train])
            y_test_num = np.array([label_to_idx[label] for label in y_test])
            
            # Создание tf.data.Dataset
            train_ds = self.create_tf_dataset(paths_train, y_train_num)
            test_ds = self.create_tf_dataset(paths_test, y_test_num)
            
            # Создание и обучение модели
            self.create_and_train_model(train_ds, test_ds)
            
            # Сохраняем модель в кеш
            self.save_model_cache(self.cnn_model, self.feature_model, 
                                 self.dataset_hash, self.model_hash)
            
            # Извлечение признаков
            self.extract_features_from_dataset(paths)
            
            # Сохраняем признаки в кеш
            self.save_features_cache(self.dataset_features, paths, labels,
                                    self.dataset_hash, self.model_hash)
            
            self.status_bar.config(
                text=f"Модель обучена и сохранена в кеш. "
                     f"Датсет: {len(paths)} изображений, {len(self.class_names)} классов"
            )
            self.update_cache_info()
            logging.info("Модель успешно обучена и сохранена в кеш")
            
        except Exception as e:
            self.status_bar.config(text=f"Ошибка инициализации: {str(e)}")
            logging.error(f"Ошибка инициализации модели: {str(e)}")
            raise
    
    def create_tf_dataset(self, paths, labels):
        """Создание tf.data.Dataset"""
        # Функция для загрузки изображений
        def load_image_np(path):
            if isinstance(path, (bytes, bytearray)):
                p = path.decode('utf-8')
            else:
                p = path
            img = self.load_and_resize(p, size=IMG_SIZE_CNN)
            return img.astype('float32') / 255.0
        
        def tf_load(path, label):
            image = tf.numpy_function(func=load_image_np, inp=[path], Tout=tf.float32)
            image.set_shape((IMG_SIZE_CNN[0], IMG_SIZE_CNN[1], 3))
            label = tf.cast(label, tf.int64)
            return image, label
        
        dataset = tf.data.Dataset.from_tensor_slices((paths.astype('str'), labels.astype('int64')))
        dataset = dataset.map(tf_load, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        
        return dataset
    
    def create_and_train_model(self, train_ds, test_ds):
        """Создание и обучение CNN модели"""
        def build_custom_cnn(input_shape=(IMG_SIZE_CNN[0], IMG_SIZE_CNN[1], 3), num_classes=None):
            inp = layers.Input(shape=input_shape)
            
            x = layers.Conv2D(32, 3, padding='same', activation='relu')(inp)
            x = layers.Conv2D(32, 3, padding='same', activation='relu')(x)
            x = layers.MaxPooling2D(2)(x)
            x = layers.BatchNormalization()(x)
            
            x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
            x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
            x = layers.MaxPooling2D(2)(x)
            x = layers.BatchNormalization()(x)
            
            x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
            x = layers.MaxPooling2D(2)(x)
            x = layers.BatchNormalization()(x)
            
            x = layers.GlobalAveragePooling2D()(x)
            x = layers.Dense(256, activation='relu', name='penultimate_dense')(x)
            x = layers.Dropout(0.4)(x)
            out = layers.Dense(num_classes, activation='softmax', name='predictions')(x)
            
            model = Model(inputs=inp, outputs=out)
            model.compile(optimizer=Adam(learning_rate=1e-3), 
                         loss='sparse_categorical_crossentropy', 
                         metrics=['accuracy'])
            return model
        
        # Создаем модель
        self.cnn_model = build_custom_cnn(num_classes=len(self.class_names))
        
        # Обучаем модель
        logging.info('Начало обучения CNN...')
        history = self.cnn_model.fit(train_ds, validation_data=test_ds, 
                                     epochs=EPOCHS, batch_size=None, verbose=0)
        
        # Оценка модели
        test_scores = self.cnn_model.evaluate(test_ds, verbose=0)
        print(f'Точность CNN на тестовых данных: {test_scores[1]:.3f}')
        logging.info(f'Обучение завершено. Точность: {test_scores[1]:.3f}')
        
        # Создаем модель для извлечения признаков
        self.feature_model = Model(inputs=self.cnn_model.input,
                                  outputs=self.cnn_model.get_layer('penultimate_dense').output)
    
    def extract_features_from_dataset(self, paths):
        """Извлечение признаков с проверкой кеша"""
        # Пытаемся загрузить из кеша
        if hasattr(self, 'dataset_hash') and hasattr(self, 'model_hash'):
            if self.load_cached_features(self.dataset_hash, self.model_hash):
                logging.info("Признаки загружены из кеша")
                return
        
        # Если не загрузилось, извлекаем заново
        logging.info("Извлечение признаков из датасета...")
        self.status_bar.config(text="Извлечение признаков из датасета...")
        self.root.update()
        
        features_list = []
        
        # Обрабатываем изображения батчами
        for i in range(0, len(paths), BATCH_SIZE):
            batch_paths = paths[i:i+BATCH_SIZE]
            batch_images = []
            
            # Загрузка и предобработка
            for path in batch_paths:
                img = self.load_and_resize(path, size=IMG_SIZE_CNN)
                img = img.astype('float32') / 255.0
                batch_images.append(img)
            
            batch_images = np.array(batch_images)
            
            # Получение признаков
            batch_features = self.feature_model.predict(batch_images, verbose=0)
            features_list.append(batch_features)
            
            # Обновление прогресса
            progress = min(i + BATCH_SIZE, len(paths))
            self.status_bar.config(text=f"Извлечение признаков: {progress}/{len(paths)}")
            self.root.update()
        
        # Объединяем все признаки
        self.dataset_features = np.vstack(features_list)
        
        # Сохраняем в кеш
        if hasattr(self, 'dataset_hash') and hasattr(self, 'model_hash'):
            self.save_features_cache(self.dataset_features, paths, self.dataset_labels,
                                    self.dataset_hash, self.model_hash)
        
        logging.info(f"Извлечено {len(self.dataset_features)} векторов признаков")
    
    def load_and_preprocess_image(self, image_path):
        """Загрузка и предобработка изображения"""
        try:
            # Загрузка изображения через OpenCV (быстрее)
            img = self.load_and_resize(image_path, size=IMG_SIZE_CNN)
            img_cl = self.load_and_resize(image_path, size=IMG_SIZE_CLASSIC)
            
            # Конвертация PIL для отображения
            img_pil = Image.fromarray(img_cl)
            
            # Нормализация для модели
            img_array = img.astype('float32') / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            return img_pil, img_array
        except Exception as e:
            raise Exception(f"Ошибка загрузки изображения: {str(e)}")
    
    def load_image(self):
        """Загрузка изображения через диалоговое окно"""
        file_path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif")]
        )
        
        if file_path:
            try:
                # Загружаем и отображаем изображение
                img_pil, _ = self.load_and_preprocess_image(file_path)
                img_pil.thumbnail((350, 350))  # Уменьшаем для отображения
                
                photo = ImageTk.PhotoImage(img_pil)
                self.image_label.config(image=photo)
                self.image_label.image = photo
                
                self.current_image_path = file_path
                self.current_image = img_pil
                
                # Обновляем информацию
                filename = os.path.basename(file_path)
                self.info_label.config(text=f"Файл: {filename}\nРазмер: {img_pil.size}")
                
                # Активируем кнопки поиска
                self.search_btn.config(state=tk.NORMAL)
                self.online_search_btn.config(state=tk.NORMAL)
                
                # Генерируем поисковый запрос
                self.generate_search_query(file_path)
                
                self.status_bar.config(text=f"Загружено: {filename}")
                logging.info(f"Загружено изображение: {file_path}")
                
            except Exception as e:
                self.status_bar.config(text=f"Ошибка загрузки: {str(e)}")
                logging.error(f"Ошибка загрузки изображения {file_path}: {str(e)}")
    
    def search_similar(self):
        """Поиск похожих товаров в датасете"""
        if not self.current_image_path:
            return
        
        try:
            # Обновляем статус
            self.status_bar.config(text="Обработка изображения...")
            self.search_btn.config(state=tk.DISABLED)
            self.online_search_btn.config(state=tk.DISABLED)
            self.root.update()
            
            # Загрузка и предобработка
            _, img_array = self.load_and_preprocess_image(self.current_image_path)
            
            # Получение признаков через CNN
            features = self.feature_model.predict(img_array, verbose=0)
            
            # Классификация
            prediction = self.cnn_model.predict(img_array, verbose=0)
            class_idx = np.argmax(prediction[0])
            class_name = self.class_names[class_idx]
            confidence = prediction[0][class_idx]
            
            # Поиск похожих товаров
            similarities = cosine_similarity(features, self.dataset_features)[0]
            
            # Создаем массив индексов, где confidence > 0.7
            high_confidence_indices = np.where(similarities > 0.7)[0]

            # Если есть такие элементы, сортируем их по убыванию confidence
            if len(high_confidence_indices) > 0:
                # Сортируем отфильтрованные индексы по значениям confidence
                sorted_high_conf = high_confidence_indices[
                    np.argsort(similarities[high_confidence_indices])[::-1]
                ]
                top_indices = sorted_high_conf.tolist()
            else:
                # Если ничего не найдено, берем лучший результат
                if len(similarities) > 0:
                    top_indices = [np.argmax(similarities)]
                else:
                    top_indices = []
            
            # Очищаем предыдущие результаты
            for item in self.tree.get_children():
                self.tree.delete(item)
            
            # Добавляем результаты в таблицу
            for i, idx in enumerate(top_indices, 1):
                similarity = similarities[idx]
                product_name = f"Товар {idx}"
                product_class = self.dataset_labels[idx]
                path = self.dataset_paths[idx]
                
                self.tree.insert("", tk.END, values=(
                    i,
                    product_name,
                    product_class,
                    f"{similarity:.3f}",
                    path
                ))
            
            # Обновляем результат классификации
            self.result_label.config(
                text=f"Найденный товар: {class_name}\nУверенность: {confidence:.2%}",
                fg='green' if confidence > 0.7 else 'orange'
            )
            
            # Переключаемся на вкладку локальных результатов
            self.notebook.select(0)
            
            # Обновляем статус
            self.status_bar.config(text=f"Поиск завершен. Найдено {len(top_indices)} похожих товаров")
            logging.info(f"Поиск выполнен для {self.current_image_path}. Класс: {class_name}")
            
        except Exception as e:
            self.status_bar.config(text=f"Ошибка поиска: {str(e)}")
            self.result_label.config(text=f"Ошибка: {str(e)}", fg='red')
            logging.error(f"Ошибка поиска: {str(e)}")
        
        finally:
            self.search_btn.config(state=tk.NORMAL)
            self.online_search_btn.config(state=tk.NORMAL)
    
    def generate_search_query(self, image_path):
        """Минимальная генерация - только чистое название класса"""
        try:
            # Используем модель для классификации
            _, img_array = self.load_and_preprocess_image(image_path)
            prediction = self.cnn_model.predict(img_array, verbose=0)
            class_idx = np.argmax(prediction[0])
            class_name = self.class_names[class_idx]
            
            # Просто преобразуем класс в читаемый вид
            query = class_name.replace('_', ' ').replace('-', ' ')
            
            # Убираем все не-буквы (кроме пробелов)
            import re
            query = re.sub(r'[^а-яА-ЯёЁa-zA-Z0-9\s]', '', query)
            
            # Убираем лишние пробелы
            query = ' '.join(query.split())
            
            # Если пусто, возвращаем общее слово
            if not query:
                query = "товар"
            
            self.search_query_var.set(query)
            
            return query
            
        except Exception as e:
            logging.error(f"Ошибка генерации запроса: {e}")
            query = "товар"
            self.search_query_var.set(query)
            return query

    def search_online(self):
        """Поиск похожих товаров в интернете"""
        if not self.current_image_path:
            return
        
        self.status_bar.config(text="Поиск в интернете...")
        self.search_btn.config(state=tk.DISABLED)
        self.online_search_btn.config(state=tk.DISABLED)
        self.root.update()
        
        # Очищаем предыдущие результаты
        for item in self.online_tree.get_children():
            self.online_tree.delete(item)
        
        # Получаем поисковый запрос
        query = self.search_query_var.get() or self.generate_search_query(self.current_image_path)
        source = self.search_source_var.get()
        
        # Создаем отдельный поток для поиска
        import threading
        search_thread = threading.Thread(
            target=self._perform_online_search,
            args=(query, source),
            daemon=True
        )
        search_thread.start()

    def _perform_online_search(self, query, source):
        try:
            found_count = 0
            
            # Google через API
            if source in ["all", "google"]:
                google_count = self.search_google_api(query)
                print(f"Google API: {google_count} товаров")
                found_count += google_count
            
            self.root.after(0, lambda: self._update_online_search_results(found_count))
            
        except Exception as e:
            print(f"Ошибка онлайн-поиска: {e}")
            import traceback
            traceback.print_exc()
            self.root.after(0, lambda: self._update_online_search_results(0))

    
    def _update_online_search_results(self, found_count):
        """Обновляет результаты поиска в UI"""
        # Переключаемся на вкладку онлайн-результатов
        self.notebook.select(1)
        
        if found_count > 0:
            self.status_bar.config(text=f"Найдено {found_count} онлайн-товаров")
        else:
            self.status_bar.config(text="Товары не найдены. Попробуйте другой запрос.")
            
        self.search_btn.config(state=tk.NORMAL)
        self.online_search_btn.config(state=tk.NORMAL)


    def search_google_api(self, query, max_results=30):
        try:
            if not self.google_api_key or not self.google_cse_id:
                logging.warning("Google API key or CSE ID not set")
                return 0

            found = 0
            seen_links = set()
            start = 1

            while found < max_results:
                num = min(10, max_results - found)

                params = {
                    "key": self.google_api_key,
                    "cx": self.google_cse_id,
                    "q": query,          # ВАЖНО: без quote()
                    "num": num,
                    "start": start,
                    "lr": "lang_ru",
                    "gl": "ru",
                    "safe": "active",
                }

                r = requests.get("https://www.googleapis.com/customsearch/v1", params=params, timeout=30)

                if r.status_code != 200:
                    logging.error(f"Google API HTTP {r.status_code}: {r.text[:300]}")
                    break

                data = r.json()
                items = data.get("items", [])

                if not items:
                    break

                for item in items:
                    title = item.get("title", "")
                    link = item.get("link", "")
                    snippet = item.get("snippet", "")

                    if not link or link in seen_links:
                        continue
                    seen_links.add(link)

                    # безопасное определение магазина
                    try:
                        store = self._detect_store_from_url(link)
                    except:
                        store = "Unknown"

                    # безопасное определение цены
                    try:
                        price = self._extract_price_from_text(title + " " + snippet)
                    except:
                        price = "—"

                    found += 1
                    idx = found

                    self.root.after(
                        0,
                        lambda idx=idx, t=title[:120], p=price, s=store, l=link:
                            self._add_online_item(idx, t, p, s, "", l)
                    )

                # следующая страница
                start += num

                # если нет nextPage — выходим
                if not data.get("queries", {}).get("nextPage"):
                    break

            return found

        except Exception as e:
            logging.exception("Google API critical error:")
            return 0



    def _detect_store_from_url(self, url):
        """Определяет магазин по URL"""
        try:
            domain = urlparse(url).netloc.lower()
            
            # Список магазинов для определения
            stores = {
                'wildberries': ['wildberries.ru', 'www.wildberries.ru'],
                'ozon': ['ozon.ru', 'www.ozon.ru'],
                'yandex': ['market.yandex.ru', 'beru.ru'],
                'aliexpress': ['aliexpress.ru', 'aliexpress.com'],
                'lamoda': ['lamoda.ru'],
                'asos': ['asos.com'],
                'citilink': ['citilink.ru'],
                'mvideo': ['mvideo.ru'],
                'eldorado': ['eldorado.ru'],
                'dns': ['dns-shop.ru'],
                'utkonos': ['utkonos.ru'],
                'perekrestok': ['perekrestok.ru'],
                'sbermarket': ['sbermarket.ru'],
            }
            
            for store_name, domains in stores.items():
                for domain_pattern in domains:
                    if domain_pattern in domain:
                        return store_name.capitalize()
            
            # Если не нашли, возвращаем домен
            return domain.split('.')[-2].capitalize() if len(domain.split('.')) >= 2 else "Интернет-магазин"
            
        except:
            return "Интернет-магазин"

    def _extract_price_from_text(self, text):
        """Извлекает цену из текста"""
        try:
            import re
            
            # Паттерны для поиска цен
            patterns = [
                r'(\d{1,3}(?:\s?\d{3})*(?:,\d{2})?)₽',  # 1 000,00₽
                r'(\d{1,3}(?:\s?\d{3})*(?:\.\d{2})?)₽',  # 1.000,00₽
                r'(\d{1,3}(?:\s?\d{3})*(?:,\d{2})?)\s*руб',  # 1 000,00 руб
                r'(\d{1,3}(?:\s?\d{3})*(?:\.\d{2})?)\s*руб',  # 1.000,00 руб
                r'цена[:\s]*(\d{1,3}(?:\s?\d{3})*)',  # цена: 1000
                r'(\d{1,3}(?:\s?\d{3})*)\s*р\.',  # 1000 р.
                r'(\d{1,3}(?:\s?\d{3})*)\s*₽',  # 1000₽
            ]
            
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    price = match.group(1)
                    # Форматируем цену
                    price = price.replace(' ', '').replace(',', '.')
                    return f"{price} ₽"
            
            # Если не нашли цену, возвращаем прочерк
            return "—"
            
        except:
            return "—"


    def _add_online_item(self, index, name, price, store, rating, link):
        """Добавляет товар в таблицу онлайн-результатов"""
        self.root.after(0, lambda: self.online_tree.insert(
            "", tk.END, values=(index, name[:80], price, store, rating, link)))
    
    def open_selected_in_browser(self):
        """Открывает выбранный товар в браузере"""
        selection = self.online_tree.selection()
        if selection:
            item = self.online_tree.item(selection[0])
            values = item['values']
            if len(values) > 5:
                link = values[5]
                webbrowser.open(link)
    
    def clear_cache(self):
        """Очищает кеш моделей и признаков"""
        try:
            # Удаляем файлы кеша
            cache_dir = Path(MODEL_CACHE_DIR)
            
            if cache_dir.exists():
                # Удаляем все файлы в директории
                for file in cache_dir.glob("*"):
                    try:
                        file.unlink()
                        logging.info(f"Удален файл: {file}")
                    except Exception as e:
                        logging.warning(f"Не удалось удалить файл {file}: {e}")
                
                logging.info("Кеш очищен")
            
            # Удаляем файл метаданных
            if os.path.exists(MODEL_INFO_FILE):
                os.remove(MODEL_INFO_FILE)
                logging.info(f"Удален файл: {MODEL_INFO_FILE}")
            
            # Сбрасываем переменные
            self.cnn_model = None
            self.feature_model = None
            self.dataset_features = None
            self.model_hash = None
            self.dataset_hash = None
            
            self.status_bar.config(text="Кеш успешно очищен. Перезагрузка модели...")
            self.update_cache_info()
            
            # Перезагружаем модель
            self.initialize_model()
            
        except Exception as e:
            self.status_bar.config(text=f"Ошибка очистки кеша: {str(e)}")
            logging.error(f"Ошибка очистки кеша: {e}")
    
    def update_cache_info(self):
        """Обновляет информацию о кеше"""
        try:
            cache_size = 0
            cache_files = 0
            
            if os.path.exists(MODEL_CACHE_DIR):
                cache_dir = Path(MODEL_CACHE_DIR)
                for file in cache_dir.glob("*"):
                    if file.is_file():
                        cache_size += file.stat().st_size
                        cache_files += 1
            
            cache_size_mb = cache_size / (1024 * 1024)
            
            if cache_files > 0:
                info_text = f"Кеш: {cache_files} файлов, {cache_size_mb:.1f} MB"
                
                if hasattr(self, 'model_hash') and self.model_hash:
                    info_text += f"\nМодель: {self.model_hash[:8]}..."
            else:
                info_text = "Кеш пуст"
            
            self.cache_info_label.config(text=info_text)
            
        except Exception as e:
            logging.error(f"Ошибка обновления информации о кеше: {e}")
            self.cache_info_label.config(text="Ошибка загрузки информации")

def main():
    """Основная функция"""
    root = tk.Tk()
    
    # Добавляем меню
    menubar = tk.Menu(root)
    root.config(menu=menubar)
    
    # Создаем приложение
    app = VisualSearchGUI(root)
    
    # Меню Файл
    file_menu = tk.Menu(menubar, tearoff=0)
    menubar.add_cascade(label="Файл", menu=file_menu)
    file_menu.add_command(label="Открыть изображение", command=app.load_image)
    file_menu.add_separator()
    file_menu.add_command(label="Выход", command=root.quit)
    
    # Меню Поиск
    search_menu = tk.Menu(menubar, tearoff=0)
    menubar.add_cascade(label="Поиск", menu=search_menu)
    search_menu.add_command(label="В датасете", command=app.search_similar)
    search_menu.add_command(label="В интернете", command=app.search_online)
    
    # Меню Кеш
    cache_menu = tk.Menu(menubar, tearoff=0)
    menubar.add_cascade(label="Кеш", menu=cache_menu)
    cache_menu.add_command(label="Очистить кеш", command=app.clear_cache)
    cache_menu.add_command(label="Обновить информацию", command=app.update_cache_info)
    
    # Меню Помощь
    help_menu = tk.Menu(menubar, tearoff=0)
    menubar.add_cascade(label="Помощь", menu=help_menu)
    help_menu.add_command(label="О программе", 
                         command=lambda: tk.messagebox.showinfo("О программе", 
                                                               "Визуальный поиск товаров\n\n"
                                                               "Возможности:\n"
                                                               "1. Поиск похожих товаров в датасете\n"
                                                               "2. Поиск товаров в интернет-магазинах\n"
                                                               "3. Кеширование моделей для быстрой загрузки"))
    
    root.mainloop()

if __name__ == "__main__":
    print("Запуск программы визуального поиска...")
    print("Функции:")
    print("1. Загрузка и обучение модели с кешированием")
    print("2. Поиск похожих товаров в датасете")
    print("3. Поиск товаров в интернет-магазинах (Wildberries, Яндекс)")
    print("4. Автоматическая генерация поисковых запросов")
    print("5. Управление кешем моделей")
    print("\nУбедитесь, что установлены необходимые библиотеки:")
    print("pip install tensorflow pillow opencv-python scikit-learn")
    print("pip install requests beautifulsoup4 joblib")

    main()