"""JPE launcher.

    python -m jpe           # launch GUI
    python -m jpe --no-gui  # headless: run a built-in analysis pipeline
"""
import sys
import argparse


def main():
    parser = argparse.ArgumentParser(description="Jovian Pattern Engine")
    parser.add_argument("--no-gui", action="store_true", help="run headless demo")
    parser.add_argument("--headless", action="store_true", help="same as --no-gui")
    parser.add_argument("--sample", default="juno_decametric", help="which sample to use")
    args = parser.parse_args()

    if args.no_gui or args.headless:
        from .audio.jovian_sources import fetch_builtin_sample
        from .pattern.analyzer import PatternAnalyzer
        from .pattern.connector import PatternConnector
        from .comparison.comparator import PatternComparator
        from .comparison.matrix import ComparisonMatrix
        from .ml import FeatureExtractor, PatternClusterer, DimensionalityReducer
        from .export.image_exporter import ImageExporter
        from .dsp import STFT, Spectrogram
        import numpy as np

        print("=" * 60)
        print("Jovian Pattern Engine — headless demo")
        print("=" * 60)
        path = fetch_builtin_sample(args.sample)
        print(f"Sample: {path}")
        analyzer = PatternAnalyzer()
        patterns = analyzer.analyze_file(path)
        print(f"\nExtracted {len(patterns)} patterns from {path}")
        for p in patterns[:5]:
            print(f"  - {p.name}: {p.time_start:.2f}-{p.time_end:.2f}s, "
                  f"{p.freq_low:.0f}-{p.freq_high:.0f}Hz, type={p.emission_type}")

        if len(patterns) >= 2:
            print("\nPairwise comparison:")
            cmp = PatternComparator()
            for i, a in enumerate(patterns):
                for b in patterns[i+1:i+2]:
                    r = cmp.compare(a, b)
                    print(f"  {a.name} ↔ {b.name}: composite={r.composite:.3f}")

            print("\nBuilding connection graph…")
            g = PatternConnector().find_connections(patterns)
            print(f"  {len(g.nodes)} nodes, {len(g.edges)} edges")

            if len(patterns) >= 2:
                cl = PatternClusterer().cluster(patterns, "dbscan", eps=1.5)
                print(f"\nDBSCAN clusters: {cl.n_clusters} groups, {cl.noise_count} noise")

                X = FeatureExtractor().extract_batch(patterns)
                X2 = DimensionalityReducer("pca").reduce(X, 2)
                out = "data/exports/cluster_map.png"
                ImageExporter().cluster_map(X2, cl.labels, out)
                print(f"Cluster map: {out}")

        # Export spectrogram of the first pattern
        if patterns:
            from .audio.loader import AudioLoader
            audio, sr = AudioLoader().load(path)
            stft = STFT(2048, 512)
            spec = stft.compute(audio, len(audio), sr)
            db = Spectrogram(log_scale=True).generate(spec, sr, 512)
            freq = np.linspace(0, sr/2, db.shape[0])
            time = np.arange(db.shape[1]) * 512 / sr
            out = "data/exports/spectrogram.png"
            ImageExporter().spectrogram(db, out, time_axis=time, freq_axis=freq)
            print(f"Spectrogram: {out}")

        # Generate a HTML report
        from .export.report_generator import ReportGenerator
        out = ReportGenerator().generate("JPE Demo", patterns)
        print(f"Report: {out}")
        print("\nDone.")
        return

    # GUI mode
    from .core.logger import setup_logging
    setup_logging()
    from PyQt6.QtWidgets import QApplication
    from .gui import MainWindow, apply_jupiter_theme

    app = QApplication(sys.argv)
    apply_jupiter_theme(app)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
