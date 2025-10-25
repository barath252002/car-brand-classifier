from bing_image_downloader import downloader

car_brands = ["mercedes", "lamborghini", "audi"]

for brand in car_brands:
    folder_name = brand.split()[0].lower()
    output_path = f"Datasets/train/"

    downloader.download(
        brand,
        limit=100,
        output_dir=output_path,
        adult_filter_off=True,
        force_replace=False,
        timeout=60
    )
