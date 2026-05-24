#!/bin/bash

SOURCE="~/Downloads/test_models"
DESTINATION="~/project/models"

# Check if the directory exists
if [ ! -d "$SOURCE" ]; then
    echo "Directory $SOURCE does not exist."
    exit 1
fi

# Ensure the destination directory exists
mkdir -p "$DESTINATION"

function extract_zip() {
    # Extract the base name of the ZIP file (without extension)
    base_name=$(basename "$1" .zip)
    echo "Extracting from $base_name.zip"
    unzip -p "$1" "meshes/model.obj"> "$DESTINATION/$base_name.obj"
}

# Retrieve all ZIP files in the folder
zip_files=("$SOURCE"/*.zip)

# Check if any ZIP files exist
if [ -e "${zip_files[0]}" ]; then
    echo "ZIP files found in $SOURCE:"
    for file in "${zip_files[@]}"; do
        extract_zip $file
    done
else
    echo "No ZIP files found in $SOURCE."
fi


