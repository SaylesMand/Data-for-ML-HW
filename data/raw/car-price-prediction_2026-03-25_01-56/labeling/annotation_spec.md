# Annotation Specification: Сегментация автомобилей по рыночной стоимости для задачи регрессии/классификации.

## 1. Task Definition
Сегментация автомобилей по рыночной стоимости для задачи регрессии/классификации.

## 2. Label Definitions
- **Budget**: Цена < ,000
- **Standard**: Цена от ,000 до ,000
- **Premium**: Цена от ,000 до ,000
- **Luxury**: Цена > ,000

## 3. Data Examples
### Class: Budget
- model: ritz | year: 2014 | price: 4020.0 | mileage: 27000.0 | fuel_type: Gasoline | transmission: Manual | source: Kaggle CarDekho | collected_at: 2026-03-25_01-56 | brand: Ford | engine: 2.0L I4 16V GDI DOHC Turbo | confidence: 0.9
- model: sx4 | year: 2013 | price: 5700.0 | mileage: 43000.0 | fuel_type: Diesel | transmission: Manual | source: Kaggle CarDekho | collected_at: 2026-03-25_01-56 | brand: Ford | engine: 2.0L I4 16V GDI DOHC Turbo | confidence: 0.9
- model: ciaz | year: 2017 | price: 8700.0 | mileage: 6900.0 | fuel_type: Gasoline | transmission: Manual | source: Kaggle CarDekho | collected_at: 2026-03-25_01-56 | brand: Ford | engine: 2.0L I4 16V GDI DOHC Turbo | confidence: 0.9

### Class: Standard
- model: fortuner | year: 2012 | price: 17880.0 | mileage: 104707.0 | fuel_type: Diesel | transmission: Automatic | source: Kaggle CarDekho | collected_at: 2026-03-25_01-56 | brand: Ford | engine: 2.0L I4 16V GDI DOHC Turbo | confidence: 0.8
- model: fortuner | year: 2015 | price: 27600.0 | mileage: 40000.0 | fuel_type: Diesel | transmission: Automatic | source: Kaggle CarDekho | collected_at: 2026-03-25_01-56 | brand: Ford | engine: 2.0L I4 16V GDI DOHC Turbo | confidence: 0.8
- model: innova | year: 2017 | price: 21600.0 | mileage: 15000.0 | fuel_type: Diesel | transmission: Automatic | source: Kaggle CarDekho | collected_at: 2026-03-25_01-56 | brand: Ford | engine: 2.0L I4 16V GDI DOHC Turbo | confidence: 0.8

### Class: Premium
- model: 540 i xDrive | year: 2019 | price: 41995.0 | mileage: 36000.0 | fuel_type: Gasoline | transmission: Automatic | source: Kaggle Used Cars | collected_at: 2026-03-25_01-56 | brand: BMW | engine: 335.0HP 3.0L Straight 6 Cylinder Engine Gasoline Fuel | confidence: 0.65
- model: Bronco Outer Banks Advanced | year: 2023 | price: 57000.0 | mileage: 3400.0 | fuel_type: Gasoline | transmission: Automatic | source: Kaggle Used Cars | collected_at: 2026-03-25_01-56 | brand: Ford | engine: 275.0HP 2.3L 4 Cylinder Engine Gasoline Fuel | confidence: 0.65
- model: AMG GLE AMG GLE 63 S-Model 4MATIC | year: 2016 | price: 46599.0 | mileage: 44000.0 | fuel_type: Gasoline | transmission: Automatic | source: Kaggle Used Cars | collected_at: 2026-03-25_01-56 | brand: Mercedes-Benz | engine: 577.0HP 5.5L 8 Cylinder Engine Gasoline Fuel | confidence: 0.65

### Class: Luxury
- model: Corvette Stingray w/2LT | year: 2022 | price: 92500.0 | mileage: 7900.0 | fuel_type: Gasoline | transmission: Automatic | source: Kaggle Used Cars | collected_at: 2026-03-25_01-56 | brand: Chevrolet | engine: 490.0HP 6.2L 8 Cylinder Engine Gasoline Fuel | confidence: 0.6
- model: Corvette Stingray Z51 | year: 2019 | price: 63900.0 | mileage: 7033.0 | fuel_type: Gasoline | transmission: Automatic | source: Kaggle Used Cars | collected_at: 2026-03-25_01-56 | brand: Chevrolet | engine: 460.0HP 6.2L 8 Cylinder Engine Gasoline Fuel | confidence: 0.6
- model: AMG G 63 Base | year: 2017 | price: 99000.0 | mileage: 39800.0 | fuel_type: Gasoline | transmission: Automatic | source: Kaggle Used Cars | collected_at: 2026-03-25_01-56 | brand: Mercedes-Benz | engine: 563.0HP 5.5L 8 Cylinder Engine Gasoline Fuel | confidence: 0.6

