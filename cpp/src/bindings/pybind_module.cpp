// pybind11 bindings - exposes the C++ DSP core to Python as `jpe_core`
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "jpe/dsp/fft_engine.hpp"
#include "jpe/dsp/stft.hpp"
#include "jpe/dsp/spectrogram.hpp"
#include "jpe/dsp/wavelet_transform.hpp"
#include "jpe/dsp/mel_filterbank.hpp"
#include "jpe/dsp/bandpass_filter.hpp"
#include "jpe/pattern/peak_detector.hpp"
#include "jpe/pattern/pattern_extractor.hpp"
#include "jpe/pattern/onset_detector.hpp"
#include "jpe/pattern/modulation_tracker.hpp"
#include "jpe/pattern/harmonic_analyzer.hpp"
#include "jpe/similarity/cross_correlator.hpp"
#include "jpe/similarity/dtw.hpp"
#include "jpe/similarity/chroma_compare.hpp"
#include "jpe/similarity/spectral_flux.hpp"
#include "jpe/audio/audio_reader.hpp"
#include "jpe/audio/audio_writer.hpp"
#include "jpe/audio/resampler.hpp"
#include "jpe/audio/buffer.hpp"
#include "jpe/export/pattern_serializer.hpp"
#include "jpe/export/image_export.hpp"

namespace py = pybind11;

PYBIND11_MODULE(jpe_core, m) {
    m.doc() = "Jovian Pattern Engine - C++ DSP Core";

    // Helper to convert 2D vector to numpy array (zero-copy where possible)
    auto vec2d_to_numpy = [](const std::vector<std::vector<float>>& m) {
        if (m.empty()) return py::array_t<float>(std::vector<std::size_t>{0, 0});
        size_t rows = m.size(), cols = m[0].size();
        std::vector<std::size_t> shape = {rows, cols};
        py::array_t<float> arr(shape);
        auto p = arr.mutable_unchecked<2>();
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < cols; ++j)
                p(i, j) = m[i][j];
        return arr;
    };

    // ---- DSP ----
    py::class_<jpe::FFTEngine>(m, "FFTEngine")
        .def(py::init<int>(), py::arg("max_size") = 8192)
        .def("forward", [](const jpe::FFTEngine& self, py::array_t<float> x) {
            auto r = x.unchecked<1>();
            return self.forward(r.data(0), (int)r.shape(0));
        })
        .def("inverse", [](const jpe::FFTEngine& self, std::vector<std::complex<float>> x) {
            return self.inverse(x.data(), (int)x.size());
        })
        .def("size", &jpe::FFTEngine::size);

    py::enum_<jpe::WindowType>(m, "WindowType")
        .value("Hann", jpe::WindowType::Hann)
        .value("Hamming", jpe::WindowType::Hamming)
        .value("Blackman", jpe::WindowType::Blackman)
        .value("Tukey", jpe::WindowType::Tukey)
        .value("Rectangular", jpe::WindowType::Rectangular);

    py::class_<jpe::STFT>(m, "STFT")
        .def(py::init<int, int, jpe::WindowType>(),
             py::arg("fft_size") = 2048,
             py::arg("hop_size") = 512,
             py::arg("window") = jpe::WindowType::Hann)
        .def("compute", [vec2d_to_numpy](const jpe::STFT& self, py::array_t<float> audio, int sr) {
            auto r = audio.unchecked<1>();
            return vec2d_to_numpy(self.compute(r.data(0), r.shape(0), sr));
        })
        .def("fft_size", &jpe::STFT::fft_size)
        .def("hop_size", &jpe::STFT::hop_size);

    py::class_<jpe::Spectrogram>(m, "Spectrogram")
        .def(py::init<bool, int>(), py::arg("log_scale") = true, py::arg("mel_bins") = 0)
        .def("generate", [vec2d_to_numpy](const jpe::Spectrogram& self, py::array_t<float> stft_mag, int sr, int hop) {
            auto r = stft_mag.unchecked<2>();
            std::vector<std::vector<float>> in(r.shape(0), std::vector<float>(r.shape(1)));
            for (size_t i = 0; i < r.shape(0); ++i)
                for (size_t j = 0; j < r.shape(1); ++j)
                    in[i][j] = r(i, j);
            return vec2d_to_numpy(self.generate(in, sr, hop));
        })
        .def("generate_mel", [vec2d_to_numpy](const jpe::Spectrogram& self, py::array_t<float> stft_mag, int sr, int hop) {
            auto r = stft_mag.unchecked<2>();
            std::vector<std::vector<float>> in(r.shape(0), std::vector<float>(r.shape(1)));
            for (size_t i = 0; i < r.shape(0); ++i)
                for (size_t j = 0; j < r.shape(1); ++j)
                    in[i][j] = r(i, j);
            return vec2d_to_numpy(self.generate_mel(in, sr, hop));
        });

    py::class_<jpe::BandpassFilter>(m, "BandpassFilter")
        .def(py::init<float, float, int, int>(),
             py::arg("low_hz"), py::arg("high_hz"),
             py::arg("sample_rate"), py::arg("order") = 4)
        .def("process", [](const jpe::BandpassFilter& self, py::array_t<float> x) {
            auto r = x.unchecked<1>();
            auto out = self.process(r.data(0), r.shape(0));
            return py::array_t<float>(out.size(), out.data());
        })
        .def("reset", &jpe::BandpassFilter::reset);

    py::class_<jpe::MelFilterbank>(m, "MelFilterbank")
        .def(py::init<int, float, float, int>(),
             py::arg("n_filters") = 80,
             py::arg("fmin") = 0.0f, py::arg("fmax") = 8000.0f,
             py::arg("sample_rate") = 48000)
        .def("apply", [vec2d_to_numpy](const jpe::MelFilterbank& self, py::array_t<float> pspec, int n_fft) {
            auto r = pspec.unchecked<2>();
            std::vector<std::vector<float>> in(r.shape(0), std::vector<float>(r.shape(1)));
            for (size_t i = 0; i < r.shape(0); ++i)
                for (size_t j = 0; j < r.shape(1); ++j)
                    in[i][j] = r(i, j);
            return vec2d_to_numpy(self.apply(in, n_fft));
        });

    py::class_<jpe::WaveletTransform>(m, "WaveletTransform")
        .def(py::init<const std::string&, float>(),
             py::arg("wavelet") = "morl", py::arg("min_scale") = 1.0f)
        .def("cwt", [vec2d_to_numpy](const jpe::WaveletTransform& self, py::array_t<float> sig) {
            auto r = sig.unchecked<1>();
            return vec2d_to_numpy(self.cwt(r.data(0), r.shape(0)));
        })
        .def("dwt", [](const jpe::WaveletTransform& self, py::array_t<float> sig, int level) {
            auto r = sig.unchecked<1>();
            auto res = self.dwt(r.data(0), r.shape(0), level);
            return py::make_tuple(
                py::array_t<float>(res.approx.size(), res.approx.data()),
                py::array_t<float>(res.detail.size(), res.detail.data()));
        });

    // ---- Pattern ----
    py::class_<jpe::PeakData>(m, "PeakData")
        .def_readwrite("frequency_hz", &jpe::PeakData::frequency_hz)
        .def_readwrite("magnitude_db", &jpe::PeakData::magnitude_db)
        .def_readwrite("frame_index", &jpe::PeakData::frame_index)
        .def_readwrite("time_s", &jpe::PeakData::time_s)
        .def_readwrite("q_factor", &jpe::PeakData::q_factor);

    py::class_<jpe::PeakDetector>(m, "PeakDetector")
        .def(py::init<float, int>(), py::arg("threshold_db") = -40.0f, py::arg("min_distance") = 5)
        .def("detect", [](const jpe::PeakDetector& self, py::array_t<float> frame, float bin_hz, int frame_idx, float time_s) {
            auto r = frame.unchecked<1>();
            return self.detect(r.data(0), r.shape(0), bin_hz, frame_idx, time_s);
        })
        .def("set_threshold", &jpe::PeakDetector::set_threshold)
        .def("set_min_distance", &jpe::PeakDetector::set_min_distance);

    py::class_<jpe::PatternData>(m, "PatternData")
        .def_readwrite("id", &jpe::PatternData::id)
        .def_readwrite("time_start", &jpe::PatternData::time_start)
        .def_readwrite("time_end", &jpe::PatternData::time_end)
        .def_readwrite("freq_low", &jpe::PatternData::freq_low)
        .def_readwrite("freq_high", &jpe::PatternData::freq_high)
        .def_readwrite("periodicity_s", &jpe::PatternData::periodicity_s)
        .def_readwrite("emission_type", &jpe::PatternData::emission_type)
        .def_readwrite("peaks", &jpe::PatternData::peaks)
        .def_readwrite("spectral_signature", &jpe::PatternData::spectral_signature);

    py::class_<jpe::PatternExtractor>(m, "PatternExtractor")
        .def(py::init<float, int, float>(),
             py::arg("peak_threshold_db") = -40.0f,
             py::arg("min_pattern_duration_frames") = 3,
             py::arg("harmonic_tolerance") = 0.02f)
        .def("extract", [](const jpe::PatternExtractor& self, py::array_t<float> spec, int sr, int hop) {
            auto r = spec.unchecked<2>();
            std::vector<std::vector<float>> in(r.shape(0), std::vector<float>(r.shape(1)));
            for (size_t i = 0; i < r.shape(0); ++i)
                for (size_t j = 0; j < r.shape(1); ++j)
                    in[i][j] = r(i, j);
            return self.extract(in, sr, hop);
        });

    py::class_<jpe::OnsetDetector>(m, "OnsetDetector")
        .def(py::init<float, int>(), py::arg("threshold") = 0.5f, py::arg("min_gap_ms") = 10)
        .def("detect", [](const jpe::OnsetDetector& self, py::array_t<float> audio, int sr) {
            auto r = audio.unchecked<1>();
            return self.detect(r.data(0), r.shape(0), sr);
        })
        .def("detect_from_spec", [](const jpe::OnsetDetector& self, py::array_t<float> spec, int hop, int sr) {
            auto r = spec.unchecked<2>();
            std::vector<std::vector<float>> in(r.shape(0), std::vector<float>(r.shape(1)));
            for (size_t i = 0; i < r.shape(0); ++i)
                for (size_t j = 0; j < r.shape(1); ++j)
                    in[i][j] = r(i, j);
            return self.detect_from_spec(in, hop, sr);
        });

    py::class_<jpe::ModulationParams>(m, "ModulationParams")
        .def_readwrite("carrier_freq_hz", &jpe::ModulationParams::carrier_freq_hz)
        .def_readwrite("am_depth", &jpe::ModulationParams::am_depth)
        .def_readwrite("am_rate_hz", &jpe::ModulationParams::am_rate_hz)
        .def_readwrite("fm_deviation_hz", &jpe::ModulationParams::fm_deviation_hz)
        .def_readwrite("fm_rate_hz", &jpe::ModulationParams::fm_rate_hz)
        .def_readwrite("snr_db", &jpe::ModulationParams::snr_db);

    py::class_<jpe::ModulationTracker>(m, "ModulationTracker")
        .def(py::init<int>(), py::arg("sample_rate") = 48000)
        .def("track", [](const jpe::ModulationTracker& self, py::array_t<float> audio) {
            auto r = audio.unchecked<1>();
            return self.track(r.data(0), r.shape(0));
        });

    py::class_<jpe::HarmonicSeries>(m, "HarmonicSeries")
        .def_readwrite("fundamental_hz", &jpe::HarmonicSeries::fundamental_hz)
        .def_readwrite("harmonics", &jpe::HarmonicSeries::harmonics)
        .def_readwrite("amplitudes", &jpe::HarmonicSeries::amplitudes)
        .def_readwrite("total_harmonic_distortion", &jpe::HarmonicSeries::total_harmonic_distortion);

    py::class_<jpe::HarmonicAnalyzer>(m, "HarmonicAnalyzer")
        .def(py::init<float>(), py::arg("tolerance_cents") = 50.0f)
        .def("analyze", [](const jpe::HarmonicAnalyzer& self, py::array_t<float> mag, float bin_hz) {
            auto r = mag.unchecked<1>();
            return self.analyze(r.data(0), r.shape(0), bin_hz);
        });

    // ---- Similarity ----
    py::class_<jpe::ComparisonData>(m, "ComparisonData")
        .def_readwrite("dtw_distance", &jpe::ComparisonData::dtw_distance)
        .def_readwrite("cross_correlation_peak", &jpe::ComparisonData::cross_correlation_peak)
        .def_readwrite("spectral_flux_distance", &jpe::ComparisonData::spectral_flux_distance)
        .def_readwrite("chroma_similarity", &jpe::ComparisonData::chroma_similarity)
        .def_readwrite("composite_score", &jpe::ComparisonData::composite_score)
        .def_readwrite("warping_path", &jpe::ComparisonData::warping_path);

    py::class_<jpe::CrossCorrelator>(m, "CrossCorrelator")
        .def(py::init<>())
        .def("correlate", [](const jpe::CrossCorrelator& self, py::array_t<float> a, py::array_t<float> b) {
            auto ra = a.unchecked<1>();
            auto rb = b.unchecked<1>();
            auto r = self.correlate(ra.data(0), ra.shape(0), rb.data(0), rb.shape(0));
            return py::make_tuple(
                py::array_t<float>(r.correlation.size(), r.correlation.data()),
                r.peak_lag, r.peak_value);
        });

    py::class_<jpe::DTW>(m, "DTW")
        .def(py::init<>())
        .def("compute", [](const jpe::DTW& self, std::vector<float> a, std::vector<float> b, int band) {
            return self.compute(a, b, band);
        });

    py::class_<jpe::ChromaCompare>(m, "ChromaCompare")
        .def_static("compute_chroma", &jpe::ChromaCompare::compute_chroma)
        .def_static("similarity", &jpe::ChromaCompare::similarity);

    py::class_<jpe::SpectralFlux>(m, "SpectralFlux")
        .def_static("distance", [](py::array_t<float> a, py::array_t<float> b) {
            auto ra = a.unchecked<1>();
            auto rb = b.unchecked<1>();
            return jpe::SpectralFlux::distance(ra.data(0), ra.shape(0), rb.data(0), rb.shape(0));
        });

    // ---- Audio ----
    py::class_<jpe::AudioReader>(m, "AudioReader")
        .def(py::init<const std::string&>())
        .def("open", &jpe::AudioReader::open)
        .def("read", &jpe::AudioReader::read)
        .def("sample_rate", &jpe::AudioReader::sample_rate)
        .def("channels", &jpe::AudioReader::channels)
        .def("duration", &jpe::AudioReader::duration)
        .def("is_open", &jpe::AudioReader::is_open)
        .def("path", &jpe::AudioReader::path);

    py::class_<jpe::AudioWriter>(m, "AudioWriter")
        .def(py::init<const std::string&, int, int>(),
             py::arg("path"), py::arg("sample_rate"), py::arg("channels") = 1)
        .def("open", &jpe::AudioWriter::open)
        .def("write", &jpe::AudioWriter::write)
        .def("close", &jpe::AudioWriter::close);

    py::class_<jpe::Resampler>(m, "Resampler")
        .def(py::init<int, int, int>(),
             py::arg("from_sr"), py::arg("to_sr"), py::arg("channels") = 1)
        .def("process", [](const jpe::Resampler& self, py::array_t<float> x) {
            auto r = x.unchecked<1>();
            auto out = self.process(r.data(0), r.shape(0));
            return py::array_t<float>(out.size(), out.data());
        });

    py::class_<jpe::RingBuffer>(m, "RingBuffer")
        .def(py::init<size_t>())
        .def("write", &jpe::RingBuffer::write)
        .def("read", &jpe::RingBuffer::read)
        .def("available", &jpe::RingBuffer::available)
        .def("clear", &jpe::RingBuffer::clear);

    // ---- Export ----
    py::class_<jpe::PatternSerializer>(m, "PatternSerializer")
        .def_static("to_json", &jpe::PatternSerializer::to_json)
        .def_static("from_json", &jpe::PatternSerializer::from_json);

    py::class_<jpe::ImageExport>(m, "ImageExport")
        .def_static("write_png", &jpe::ImageExport::write_png)
        .def_static("write_svg", &jpe::ImageExport::write_svg);
}
