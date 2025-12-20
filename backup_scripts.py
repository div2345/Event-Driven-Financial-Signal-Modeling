import shutil
import os
from pathlib import Path
from datetime import datetime

def backup_project():
    # Define paths
    base_dir = Path.cwd()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_filename = f"EventDriven_Project_Backup_{timestamp}.zip"
    
    # Items to include in the backup
    items_to_backup = [
        "src",
        "config",
        "requirements.txt",
        "README.md",
        "project_code_documentation.md",
        ".env"
    ]
    
    print(f"Creating backup: {backup_filename}...")
    
    # Create a temporary folder to organize the zip
    temp_dir = base_dir / "temp_backup"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir()
    
    try:
        for item in items_to_backup:
            src_path = base_dir / item
            dst_path = temp_dir / item
            
            if src_path.exists():
                if src_path.is_dir():
                    shutil.copytree(src_path, dst_path)
                else:
                    shutil.copy2(src_path, dst_path)
            else:
                print(f"Warning: {item} not found.")
        
        # Create ZIP
        shutil.make_archive(backup_filename.replace(".zip", ""), 'zip', temp_dir)
        print(f"Backup created successfully: {base_dir / backup_filename}")
        
    finally:
        # Cleanup
        if temp_dir.exists():
            shutil.rmtree(temp_dir)

if __name__ == "__main__":
    backup_project()
