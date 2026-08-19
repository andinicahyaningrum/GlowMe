-- GlowMe! Skincare Recommendation System MySQL Schema

-- 1. Create Database
CREATE DATABASE IF NOT EXISTS glowme;
USE glowme;

-- 2. Users Table (Stores user name and age from questionnaire inputs)
CREATE TABLE IF NOT EXISTS users (
    id INT(8) AUTO_INCREMENT PRIMARY KEY,
    nama VARCHAR(50) NOT NULL,
    usia INT(3) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 3. Products Table (For dataset of skincare products)
CREATE TABLE IF NOT EXISTS products (
    id INT(8) AUTO_INCREMENT PRIMARY KEY,
    nama_produk VARCHAR(50) NOT NULL,
    brand VARCHAR(15) NOT NULL,
    kategori VARCHAR(15) NOT NULL,
    jenis_kulit VARCHAR(15) NULL,
    kandungan_utama TEXT NULL,
    concern TEXT NULL,
    harga DECIMAL(10, 2) NULL,
    gambar VARCHAR(255) DEFAULT 'default.png',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 4. Questionnaire Table (For logging survey attempts)
CREATE TABLE IF NOT EXISTS questionnaire (
    id INT(8) AUTO_INCREMENT PRIMARY KEY,
    user_id INT(8) NULL,
    nama VARCHAR(50) NOT NULL,
    usia INT(3) NOT NULL,
    produk VARCHAR(15) NOT NULL,
    skin VARCHAR(15) NOT NULL,
    concern VARCHAR(255) NOT NULL,
    budget VARCHAR(50) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 5. Riwayat Table (For recommendation history - supports deletion)
CREATE TABLE IF NOT EXISTS riwayat (
    id INT(8) AUTO_INCREMENT PRIMARY KEY,
    user_id INT(8) NULL,
    nama VARCHAR(50) NOT NULL,
    usia INT(3) NOT NULL,
    produk VARCHAR(15) NOT NULL,
    skin VARCHAR(15) NOT NULL,
    concern VARCHAR(255) NOT NULL,
    budget VARCHAR(50) NOT NULL,
    rekomendasi VARCHAR(100) NOT NULL,
    tanggal VARCHAR(100) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
