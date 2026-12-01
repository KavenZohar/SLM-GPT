def print_progress_bar(label, i, total):
    percent = i / total * 100
    bar_length = 20
    
    filled = int(bar_length * i / total)
    bar = "█" * filled + "░" * (bar_length - filled)
    
    print(
        f"\r+ {label} {bar} {percent:.0f}% | {i}/{total}",
        end="",
        flush=True
    )
    
    if i == total:
        print()
