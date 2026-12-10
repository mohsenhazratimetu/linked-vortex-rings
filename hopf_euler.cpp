#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <fftw3.h>
#endif

namespace {
using Complex = std::complex<double>;
using Spectrum = std::array<std::vector<Complex>, 3>;
using Field = std::array<std::vector<double>, 3>;
using Vec3 = std::array<double, 3>;
constexpr double pi = 3.1415926535897932384626433832795;
constexpr double box = 6.0;
constexpr double origin = -box / 2.0;
constexpr double circulation = 1.0;
constexpr int marker_points = 128;
constexpr int probes_per_ring = 3;
constexpr int cauchy_probes_per_ring = 8;
constexpr double probe_offset = 0.002;
struct Options {
    int grid = 64;
    int frames = 61;
    double end_time = 7.0;
    double sigma = 0.22;
    double cfl = 0.45;
    bool material_skin = false;
    bool vorticity_vectors = false;
    bool compressible = false;
    double gamma = 1.4;
    double sound_speed = 2.0;
    double density_amplitude = 0.04;
    double shear_viscosity = 0.0;
    double ring_tilt_degrees = 10.0;
    double ring_center_offset = 0.7;
    int skin_sections = 128;
    int skin_azimuths = 16;
    double skin_radius = 0.0; // Zero selects 0.85 times the core sigma.
    std::string flow = "hopf";
    std::filesystem::path output = "run";
};

int parse_int(const std::string& input) {
    std::size_t used = 0;
    const int value = std::stoi(input, &used);
    if (used != input.size()) throw std::runtime_error("Expected integer: " + input);
    return value;
}

double parse_double(const std::string& input) {
    std::size_t used = 0;
    const double value = std::stod(input, &used);
    if (used != input.size() || !std::isfinite(value))
        throw std::runtime_error("Expected finite number: " + input);
    return value;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--compressible") {
            options.compressible = true;
            continue;
        }
        if (flag == "--vorticity-vectors") {
            options.vorticity_vectors = true;
            continue;
        }
        if (flag == "--material-skin") {
            options.material_skin = true;
            continue;
        }
        if (i + 1 == argc) throw std::runtime_error("Missing value for " + flag);
        const std::string value = argv[++i];
        if (flag == "--grid") options.grid = parse_int(value);
        else if (flag == "--frames") options.frames = parse_int(value);
        else if (flag == "--end-time") options.end_time = parse_double(value);
        else if (flag == "--core-sigma") options.sigma = parse_double(value);
        else if (flag == "--cfl") options.cfl = parse_double(value);
        else if (flag == "--skin-sections") options.skin_sections = parse_int(value);
        else if (flag == "--skin-azimuths") options.skin_azimuths = parse_int(value);
        else if (flag == "--skin-radius") {
            options.skin_radius = parse_double(value);
            if (options.skin_radius <= 0.0 || options.skin_radius >= 0.5)
                throw std::runtime_error("--skin-radius must be between 0 and 0.5.");
        }
        else if (flag == "--gamma") options.gamma = parse_double(value);
        else if (flag == "--sound-speed") options.sound_speed = parse_double(value);
        else if (flag == "--density-amplitude") options.density_amplitude = parse_double(value);
        else if (flag == "--shear-viscosity") options.shear_viscosity = parse_double(value);
        else if (flag == "--ring-tilt") options.ring_tilt_degrees = parse_double(value);
        else if (flag == "--ring-center-offset") options.ring_center_offset = parse_double(value);
        else if (flag == "--case") options.flow = value;
        else if (flag == "--output") options.output = value;
        else throw std::runtime_error("Unknown option: " + flag);
    }
    if (options.grid < 16 || options.grid > 256 || (options.grid & (options.grid - 1)))
        throw std::runtime_error("--grid must be a power of two from 16 to 256.");
    if (options.frames < 2 || options.frames > 10000 || options.end_time <= 0.0)
        throw std::runtime_error("Use at least two frames and a positive end time.");
    if (options.sigma <= 0.0 || options.sigma >= 0.5)
        throw std::runtime_error("--core-sigma must be between 0 and 0.5.");
    if (options.cfl <= 0.0 || options.cfl > 0.9)
        throw std::runtime_error("--cfl must lie in (0, 0.9].");
    if (options.flow != "hopf" && options.flow != "tilted-hopf" &&
        options.flow != "single" && options.flow != "abc")
        throw std::runtime_error("--case must be hopf, tilted-hopf, single, or abc.");
    if (options.ring_tilt_degrees <= 0.0 || options.ring_tilt_degrees >= 90.0)
        throw std::runtime_error("--ring-tilt must be between 0 and 90 degrees.");
    if (options.ring_center_offset <= 0.0 || options.ring_center_offset >= 1.0)
        throw std::runtime_error("--ring-center-offset must be between 0 and 1 for a linked pair.");
    if (options.material_skin && options.flow == "abc")
        throw std::runtime_error("--material-skin requires a ring case.");
    if (options.skin_sections < 8 || options.skin_sections > 1024 ||
        options.skin_azimuths < 4 || options.skin_azimuths > 128)
        throw std::runtime_error("Use 8–1024 skin sections and 4–128 skin azimuths.");
    if (options.compressible && (options.gamma <= 1.0 || options.sound_speed <= 0.0 ||
                                 options.density_amplitude < 0.0 || options.density_amplitude >= 1.0))
        throw std::runtime_error("Compressible Euler requires gamma > 1, sound speed > 0, and density amplitude in [0,1).");
    if (options.shear_viscosity < 0.0 || (options.shear_viscosity > 0.0 && !options.compressible))
        throw std::runtime_error("Shear viscosity must be nonnegative and requires --compressible when positive.");
    if (options.output.empty()) throw std::runtime_error("Provide an output directory.");
    return options;
}

class FourierTransform {
public:
    explicit FourierTransform(int n)
        : n_(n), total_(static_cast<std::size_t>(n) * n * n)
#ifdef __APPLE__
        , real_(total_), imag_(total_)
#endif
    {
#ifdef __APPLE__
        for (int length = n; length > 1; length /= 2) ++log2n_;
        setup_ = vDSP_create_fftsetupD(log2n_, kFFTRadix2);
        if (!setup_) throw std::runtime_error("Accelerate FFT setup failed.");
#else
        work_ = fftw_alloc_complex(total_);
        if (!work_) throw std::runtime_error("FFTW work allocation failed.");
        forward_ = fftw_plan_dft_3d(n_, n_, n_, work_, work_, FFTW_FORWARD, FFTW_ESTIMATE);
        inverse_ = fftw_plan_dft_3d(n_, n_, n_, work_, work_, FFTW_BACKWARD, FFTW_ESTIMATE);
        if (!forward_ || !inverse_) {
            if (forward_) fftw_destroy_plan(forward_);
            if (inverse_) fftw_destroy_plan(inverse_);
            fftw_free(work_);
            throw std::runtime_error("FFTW setup failed.");
        }
#endif
    }

    ~FourierTransform() {
#ifdef __APPLE__
        vDSP_destroy_fftsetupD(setup_);
#else
        fftw_destroy_plan(forward_);
        fftw_destroy_plan(inverse_);
        fftw_free(work_);
#endif
    }

    FourierTransform(const FourierTransform&) = delete;
    FourierTransform& operator=(const FourierTransform&) = delete;

    void forward(const std::vector<double>& source, std::vector<Complex>& dest) {
        for (std::size_t i = 0; i < total_; ++i) set(i, source[i], 0.0);
        execute(false);
        for (std::size_t i = 0; i < total_; ++i) dest[i] = {real(i), imag(i)};
    }

    void inverse(const std::vector<Complex>& source, std::vector<double>& dest) {
        for (std::size_t i = 0; i < total_; ++i) set(i, source[i].real(), source[i].imag());
        execute(true);
        const double normalization = 1.0 / static_cast<double>(total_);
        for (std::size_t i = 0; i < total_; ++i) dest[i] = real(i) * normalization;
    }

private:
    int n_;
    std::size_t total_;
#ifdef __APPLE__
    vDSP_Length log2n_ = 0;
    FFTSetupD setup_ = nullptr;
    std::vector<double> real_, imag_;
#else
    fftw_complex* work_ = nullptr;
    fftw_plan forward_ = nullptr, inverse_ = nullptr;
#endif

    void set(std::size_t i, double re, double im) {
#ifdef __APPLE__
        real_[i] = re;
        imag_[i] = im;
#else
        work_[i][0] = re;
        work_[i][1] = im;
#endif
    }

    double real(std::size_t i) const {
#ifdef __APPLE__
        return real_[i];
#else
        return work_[i][0];
#endif
    }

    double imag(std::size_t i) const {
#ifdef __APPLE__
        return imag_[i];
#else
        return work_[i][1];
#endif
    }

    void execute(bool inverse) {
#ifdef __APPLE__
        const int direction = inverse ? FFT_INVERSE : FFT_FORWARD;
        const int plane = n_ * n_;
        for (int z = 0; z < n_; ++z) {
            DSPDoubleSplitComplex layer{real_.data() + z * plane, imag_.data() + z * plane};
            vDSP_fft2d_zipD(setup_, &layer, 1, n_, log2n_, log2n_, direction);
        }
        DSPDoubleSplitComplex cube{real_.data(), imag_.data()};
        vDSP_fftm_zipD(setup_, &cube, plane, 1, log2n_, plane, direction);
#else
        fftw_execute(inverse ? inverse_ : forward_);
#endif
    }
};

struct Mode {
    double kx, ky, kz, inverse_norm_squared;
};

struct Ring {
    Vec3 center, first_axis, second_axis;
};

const Ring horizontal{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
const Ring vertical{{1, 0, 0}, {1, 0, 0}, {0, 0, 1}};

double dot(const Vec3& a, const Vec3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Spectrum allocate_spectrum(std::size_t count) {
    return {std::vector<Complex>(count), std::vector<Complex>(count), std::vector<Complex>(count)};
}

Field allocate_field(std::size_t count) {
    return {std::vector<double>(count), std::vector<double>(count), std::vector<double>(count)};
}

struct Diagnostics {
    double energy = 0.0;
    double helicity = 0.0;
    double enstrophy = 0.0;
    double divergence_rms = 0.0;
    double max_vorticity = 0.0;
    double abc_relative_l2 = 0.0;
    double mass = 0.0;
    double total_energy = 0.0;
    double perturbation_energy = 0.0;
    double density_min = 0.0;
    double density_max = 0.0;
    double max_mach = 0.0;
    double high_mode_fraction = 0.0;
    double viscous_dissipation = 0.0;
};

struct CauchyProbe {
    std::size_t center;
    std::size_t minus;
    std::size_t plus;
    double initial_magnitude;
};

class EulerSolver {
public:
    explicit EulerSolver(const Options& options)
        : options_(options), n_(options.grid), total_(static_cast<std::size_t>(n_) * n_ * n_),
          dx_(box / n_), fft_(n_), modes_(total_), current_(allocate_spectrum(total_)),
          stage_(allocate_spectrum(total_)), rhs_(allocate_spectrum(total_)), curl_(total_),
          velocity_(allocate_field(total_)), vorticity_(allocate_field(total_)), product_(total_) {
        if (options_.shear_viscosity > 0.0) kinematic_viscosity_.resize(total_);
        if (options_.flow == "hopf") rings_ = {horizontal, vertical};
        if (options_.flow == "tilted-hopf") {
            // Zhao and Scalo (2021), equation (3.2), with unit ring radius.
            const double tilt = options_.ring_tilt_degrees * pi / 180.0;
            const double cosine = std::cos(tilt);
            const double sine = std::sin(tilt);
            const double offset = options_.ring_center_offset;
            rings_ = {{{-offset, 0, 0}, {1, 0, 0}, {0, cosine, sine}},
                      {{offset, 0, 0}, {1, 0, 0}, {0, cosine, -sine}}};
        }
        if (options_.flow == "single") rings_ = {horizontal};
        initialize_modes();
        initialize_velocity();
        for (const Ring& ring : rings_) {
            for (int j = 0; j < marker_points; ++j) {
                const double t = 2.0 * pi * j / marker_points;
                Vec3 point;
                for (int c = 0; c < 3; ++c)
                    point[c] = ring.center[c] + std::cos(t) * ring.first_axis[c]
                             + std::sin(t) * ring.second_axis[c];
                markers_.push_back(point);
            }
        }
        // Seed passive particles around a single cross-section of each tube.
        // The section azimuths keep the two probe groups apart in the 3-D view.
        for (std::size_t ring_index = 0; ring_index < rings_.size(); ++ring_index) {
            const Ring& ring = rings_[ring_index];
            const double azimuth = (ring_index == 0 ? 95.0 : 120.0) * pi / 180.0;
            const auto& a = ring.first_axis;
            const auto& b = ring.second_axis;
            const Vec3 binormal{a[1] * b[2] - a[2] * b[1],
                                a[2] * b[0] - a[0] * b[2],
                                a[0] * b[1] - a[1] * b[0]};
            const double probe_radius = 1.45 * options_.sigma;
            for (int j = 0; j < probes_per_ring; ++j) {
                const double phase = 2.0 * pi * j / probes_per_ring;
                Vec3 probe;
                for (int c = 0; c < 3; ++c) {
                    const double radial = std::cos(azimuth) * a[c] + std::sin(azimuth) * b[c];
                    probe[c] = ring.center[c] + (1.0 + probe_radius * std::cos(phase)) * radial
                             + probe_radius * std::sin(phase) * binormal[c];
                }
                markers_.push_back(probe);
            }
        }
        if (options_.material_skin) seed_material_skin();
        skin_end_ = markers_.size();
        if (options_.compressible) {
            initialize_density();
            seed_cauchy_probes();
        }
        marker_stage_.resize(markers_.size());
    }

    void run() {
        std::filesystem::create_directories(options_.output);
        write_metadata();
        std::ofstream report(options_.output / "diagnostics.csv");
        if (!report) throw std::runtime_error("Cannot open diagnostics.csv.");
        report << "index,time,kinetic_energy,helicity,enstrophy,divergence_rms,max_vorticity,abc_relative_l2";
        std::ofstream probes;
        if (options_.compressible) {
            report << ",mass,total_energy,perturbation_energy,density_min,density_max,max_mach,high_mode_fraction";
            if (options_.shear_viscosity > 0.0) report << ",viscous_dissipation";
            if (!cauchy_probes_.empty()) {
                probes.open(options_.output / "cauchy_probes.csv");
                if (!probes) throw std::runtime_error("Cannot open cauchy_probes.csv.");
                probes << "index,time,probe,ring,center_index,x,y,z,density,omega_x,omega_y,omega_z,"
                       << "q_x,q_y,q_z,cauchy_x,cauchy_y,cauchy_z,relative_error\n"
                       << std::setprecision(16);
            }
        }
        report << '\n' << std::setprecision(16);

        double time = 0.0;
        for (int frame = 0; frame < options_.frames; ++frame) {
            const double target = options_.end_time * frame / (options_.frames - 1);
            evaluate_fields(current_, log_density_);
            while (target - time > 1.0e-13) {
                double speed = 0.0;
                for (std::size_t i = 0; i < total_; ++i)
                    speed = std::max(speed, std::abs(velocity_[0][i]) + std::abs(velocity_[1][i]) + std::abs(velocity_[2][i]));
                if (options_.compressible) {
                    const double max_log_density = *std::max_element(h_.begin(), h_.end());
                    speed += std::sqrt(3.0) * sound_speed(max_log_density);
                }
                double cfl_dt = options_.cfl * dx_ / std::max(speed, 1.0e-14);
                if (options_.shear_viscosity > 0.0) {
                    const double min_log_density = *std::min_element(h_.begin(), h_.end());
                    const double max_wave_number = (2.0 * pi / box) * ((n_ - 1) / 3);
                    // The longitudinal viscous eigenvalue has magnitude (4/3) nu |k|^2.
                    const double diffusion_rate = 4.0 * options_.shear_viscosity *
                        std::exp(-min_log_density) * max_wave_number * max_wave_number;
                    cfl_dt = std::min(cfl_dt, options_.cfl / diffusion_rate);
                }
                const double dt = std::min(cfl_dt, target - time);
                if (!(dt > 0.0) || time + dt == time)
                    throw std::runtime_error("Time step collapsed. Check the flow state and viscosity.");
                advance(dt);
                time += dt;
                evaluate_fields(current_, log_density_);
            }
            const Diagnostics d = write_snapshot(frame);
            if (!std::isfinite(d.energy) || !std::isfinite(d.max_vorticity))
                throw std::runtime_error("Nonfinite flow detected. Try a smaller CFL or shorter time window.");
            report << frame << ',' << target << ',' << d.energy << ',' << d.helicity << ','
                   << d.enstrophy << ',' << d.divergence_rms << ',' << d.max_vorticity << ','
                   << d.abc_relative_l2;
            if (options_.compressible) {
                if (!std::isfinite(d.total_energy) || !std::isfinite(d.max_mach) || d.density_min <= 0.0)
                    throw std::runtime_error("Invalid compressible state.");
                report << ',' << d.mass << ',' << d.total_energy << ',' << d.perturbation_energy << ','
                       << d.density_min << ',' << d.density_max << ',' << d.max_mach << ',' << d.high_mode_fraction;
                if (options_.shear_viscosity > 0.0) report << ',' << d.viscous_dissipation;
                if (probes.is_open()) write_cauchy_probes(probes, frame, target);
            }
            report << '\n';
            report.flush();
            if (probes.is_open()) probes.flush();
            if (frame == 0 || frame == options_.frames - 1 || frame % 10 == 0)
                std::cout << "Saved " << frame + 1 << '/' << options_.frames << " frames at t=" << target
                          << ", E=" << d.energy << ", H=" << d.helicity << std::endl;
        }
    }

private:
    Options options_;
    int n_;
    std::size_t total_;
    double dx_;
    FourierTransform fft_;
    std::vector<Mode> modes_;
    Spectrum current_, stage_, rhs_;
    std::vector<Complex> curl_;
    Field velocity_, vorticity_;
    std::vector<double> product_;
    std::vector<Ring> rings_;
    std::vector<Vec3> markers_, marker_stage_;
    std::size_t skin_end_ = 0;
    std::vector<CauchyProbe> cauchy_probes_;
    std::vector<Complex> log_density_, log_density_stage_, log_density_rhs_, bernoulli_;
    std::vector<double> h_, density_advection_;
    std::vector<double> kinematic_viscosity_;

    double sound_speed(double h) const {
        return options_.sound_speed * std::exp(0.5 * (options_.gamma - 1.0) * h);
    }

    double skin_radius() const {
        return options_.skin_radius > 0.0 ? options_.skin_radius : 0.85 * options_.sigma;
    }

    void seed_material_skin() {
        // Both parameters are periodic. Every vertex follows the same numerical
        // flow map as the centerline and probe particles.
        const auto sections = options_.skin_sections;
        const auto azimuths = options_.skin_azimuths;
        const auto radius = skin_radius();
        markers_.reserve(markers_.size() + rings_.size() * sections * azimuths);
        for (const Ring& ring : rings_) {
            const auto& a = ring.first_axis;
            const auto& b = ring.second_axis;
            const Vec3 binormal{a[1] * b[2] - a[2] * b[1],
                                a[2] * b[0] - a[0] * b[2],
                                a[0] * b[1] - a[1] * b[0]};
            for (int section = 0; section < sections; ++section) {
                const double theta = 2.0 * pi * section / sections;
                Vec3 radial;
                for (int c = 0; c < 3; ++c)
                    radial[c] = std::cos(theta) * a[c] + std::sin(theta) * b[c];
                for (int sample = 0; sample < azimuths; ++sample) {
                    const double phi = 2.0 * pi * sample / azimuths;
                    const double radial_offset = 1.0 + radius * std::cos(phi);
                    const double normal_offset = radius * std::sin(phi);
                    Vec3 position;
                    for (int c = 0; c < 3; ++c)
                        position[c] = ring.center[c] + radial_offset * radial[c] + normal_offset * binormal[c];
                    markers_.push_back(position);
                }
            }
        }
    }

    std::size_t index(int x, int y, int z) const {
        return (static_cast<std::size_t>(z) * n_ + y) * n_ + x;
    }

    void initialize_modes() {
        const double fundamental = 2.0 * pi / box;
        // Retain exactly |mode| < N/3 in all dimensions so quadratic products cannot alias into the retained band.
        const int cutoff = (n_ - 1) / 3;
        for (int z = 0; z < n_; ++z)
            for (int y = 0; y < n_; ++y)
                for (int x = 0; x < n_; ++x) {
                    const int mx = x <= n_ / 2 ? x : x - n_;
                    const int my = y <= n_ / 2 ? y : y - n_;
                    const int mz = z <= n_ / 2 ? z : z - n_;
                    const int square = mx * mx + my * my + mz * mz;
                    const bool retained = square > 0 && std::max({std::abs(mx), std::abs(my), std::abs(mz)}) <= cutoff;
                    modes_[index(x, y, z)] = {fundamental * mx, fundamental * my, fundamental * mz,
                        retained ? 1.0 / (fundamental * fundamental * square) : 0.0};
                }
    }

    Vec3 abc_velocity(int x, int y, int z) const {
        const double k = 2.0 * pi / box;
        const double cx = k * (origin + dx_ * x);
        const double cy = k * (origin + dx_ * y);
        const double cz = k * (origin + dx_ * z);
        return {std::sin(cz) + std::cos(cy), std::sin(cx) + std::cos(cz), std::sin(cy) + std::cos(cx)};
    }

    void initialize_velocity() {
        if (options_.flow == "abc") {
            for (int z = 0; z < n_; ++z)
                for (int y = 0; y < n_; ++y)
                    for (int x = 0; x < n_; ++x) {
                        const auto u = abc_velocity(x, y, z);
                        for (int c = 0; c < 3; ++c) velocity_[c][index(x, y, z)] = u[c];
                    }
            for (int c = 0; c < 3; ++c) fft_.forward(velocity_[c], current_[c]);
            project(current_);
            return;
        }

        // The Fourier transform of the tangent line distribution of a unit circular ring
        // is 2*pi*i*J1(|k_parallel|) times its in-plane perpendicular direction.
        // A Gaussian multiplier mollifies the line and makes a smooth finite-core tube.
        // The line integral is solenoidal because the centerline is closed.
        const double fft_factor = circulation * static_cast<double>(total_) / (box * box * box);
        for (std::size_t i = 0; i < total_; ++i) {
            const Mode m = modes_[i];
            if (m.inverse_norm_squared == 0.0) continue;
            const Vec3 k{m.kx, m.ky, m.kz};
            const double k_squared = 1.0 / m.inverse_norm_squared;
            const double gaussian = std::exp(-0.5 * options_.sigma * options_.sigma * k_squared);
            std::array<Complex, 3> omega{};
            for (const Ring& ring : rings_) {
                const double ku = dot(k, ring.first_axis);
                const double kv = dot(k, ring.second_axis);
                const double q = std::hypot(ku, kv);
                if (q <= 1.0e-14) continue;
                const double shift = origin * (m.kx + m.ky + m.kz) - dot(k, ring.center);
                const double factor = fft_factor * gaussian * 2.0 * pi * ::j1(q) / q;
                const Complex amplitude = Complex(0.0, factor) * std::polar(1.0, shift);
                for (int c = 0; c < 3; ++c)
                    omega[c] += amplitude * (kv * ring.first_axis[c] - ku * ring.second_axis[c]);
            }
            const Complex imaginary_inverse(0.0, m.inverse_norm_squared);
            current_[0][i] = imaginary_inverse * (m.ky * omega[2] - m.kz * omega[1]);
            current_[1][i] = imaginary_inverse * (m.kz * omega[0] - m.kx * omega[2]);
            current_[2][i] = imaginary_inverse * (m.kx * omega[1] - m.ky * omega[0]);
        }
        project(current_);
    }

    void project(Spectrum& field) const {
        // Leray projection incorporates the pressure gradient of incompressible Euler.
        for (std::size_t i = 0; i < total_; ++i) {
            const Mode m = modes_[i];
            if (m.inverse_norm_squared == 0.0) {
                for (auto& component : field) component[i] = 0.0;
                continue;
            }
            const Complex parallel = (m.kx * field[0][i] + m.ky * field[1][i] + m.kz * field[2][i])
                                   * m.inverse_norm_squared;
            field[0][i] -= m.kx * parallel;
            field[1][i] -= m.ky * parallel;
            field[2][i] -= m.kz * parallel;
        }
    }

    void initialize_density() {
        log_density_.resize(total_);
        log_density_stage_.resize(total_);
        log_density_rhs_.resize(total_);
        bernoulli_.resize(total_);
        h_.resize(total_);
        density_advection_.resize(total_);

        const double fundamental = 2.0 * pi / n_;
        for (int z = 0; z < n_; ++z)
            for (int y = 0; y < n_; ++y)
                for (int x = 0; x < n_; ++x) {
                    const double modulation = std::cos(fundamental * (x + z) + 0.4) *
                                              std::cos(fundamental * y - 0.6);
                    h_[index(x, y, z)] = std::log1p(options_.density_amplitude * modulation);
                }
        fft_.forward(h_, log_density_);
        for (std::size_t i = 1; i < total_; ++i)
            if (modes_[i].inverse_norm_squared == 0.0) log_density_[i] = 0.0;
    }

    void seed_cauchy_probes() {
        evaluate_fields(current_, log_density_);
        for (std::size_t ring = 0; ring < rings_.size(); ++ring)
            for (int j = 0; j < cauchy_probes_per_ring; ++j) {
                const std::size_t center = ring * marker_points + j * marker_points / cauchy_probes_per_ring;
                const Vec3 position = markers_[center];
                double h = 0.0;
                const Vec3 omega = interpolate_field(position, vorticity_, &h);
                const double omega_norm = std::sqrt(dot(omega, omega));
                if (omega_norm <= 1.0e-12) throw std::runtime_error("Missing initial vorticity at a Cauchy probe.");
                Vec3 minus, plus;
                for (int c = 0; c < 3; ++c) {
                    const double displacement = probe_offset * omega[c] / omega_norm;
                    minus[c] = position[c] - displacement;
                    plus[c] = position[c] + displacement;
                }
                const std::size_t satellite = markers_.size();
                markers_.push_back(minus);
                markers_.push_back(plus);
                cauchy_probes_.push_back({center, satellite, satellite + 1, omega_norm * std::exp(-h)});
            }
    }

    void evaluate_fields(const Spectrum& u, const std::vector<Complex>& h) {
        for (int c = 0; c < 3; ++c) fft_.inverse(u[c], velocity_[c]);
        if (options_.compressible) fft_.inverse(h, h_);
        const Complex imaginary(0.0, 1.0);
        for (int c = 0; c < 3; ++c) {
            const int a = (c + 1) % 3, b = (c + 2) % 3;
            for (std::size_t i = 0; i < total_; ++i) {
                const auto& m = modes_[i];
                const std::array<double, 3> k{m.kx, m.ky, m.kz};
                curl_[i] = imaginary * (k[a] * u[b][i] - k[b] * u[a][i]);
            }
            fft_.inverse(curl_, vorticity_[c]);
        }
    }

    void evaluate_rhs(const Spectrum& u, const std::vector<Complex>& h) {
        // Both models use the rotational form of advection.
        for (int c = 0; c < 3; ++c) {
            const int a = (c + 1) % 3, b = (c + 2) % 3;
            for (std::size_t i = 0; i < total_; ++i)
                product_[i] = velocity_[a][i] * vorticity_[b][i] - velocity_[b][i] * vorticity_[a][i];
            fft_.forward(product_, rhs_[c]);
        }
        if (options_.compressible) {
            evaluate_compressible_rhs(u, h);
            if (options_.shear_viscosity > 0.0) add_viscous_rhs(u);
        } else {
            project(rhs_);
        }
    }

    void evaluate_compressible_rhs(const Spectrum& u, const std::vector<Complex>& h) {
        const Complex imaginary(0.0, 1.0);
        const double exponent = options_.gamma - 1.0;
        const double enthalpy_scale = options_.sound_speed * options_.sound_speed / exponent;
        // du/dt = u cross curl(u) - grad(0.5 |u|^2 + enthalpy).
        for (std::size_t i = 0; i < total_; ++i) {
            const Vec3 velocity{velocity_[0][i], velocity_[1][i], velocity_[2][i]};
            product_[i] = 0.5 * dot(velocity, velocity) + enthalpy_scale * std::expm1(exponent * h_[i]);
        }
        fft_.forward(product_, bernoulli_);

        // d(log rho)/dt = -u dot grad(log rho) - div(u).
        std::fill(density_advection_.begin(), density_advection_.end(), 0.0);
        for (int c = 0; c < 3; ++c) {
            for (std::size_t i = 0; i < total_; ++i) {
                const auto& m = modes_[i];
                const Vec3 k{m.kx, m.ky, m.kz};
                curl_[i] = imaginary * k[c] * h[i];
            }
            fft_.inverse(curl_, product_);
            for (std::size_t i = 0; i < total_; ++i)
                density_advection_[i] -= velocity_[c][i] * product_[i];
        }
        fft_.forward(density_advection_, log_density_rhs_);

        // Keep the mean and apply the Fourier cutoff to the other modes.
        for (std::size_t i = 1; i < total_; ++i) {
            const auto& m = modes_[i];
            if (m.inverse_norm_squared == 0.0) {
                log_density_rhs_[i] = 0.0;
                for (auto& component : rhs_) component[i] = 0.0;
                continue;
            }
            log_density_rhs_[i] -= imaginary * (m.kx * u[0][i] + m.ky * u[1][i] + m.kz * u[2][i]);
            const Complex gradient = imaginary * bernoulli_[i];
            rhs_[0][i] -= m.kx * gradient;
            rhs_[1][i] -= m.ky * gradient;
            rhs_[2][i] -= m.kz * gradient;
        }
    }

    void add_viscous_rhs(const Spectrum& u) {
        // For constant dynamic shear viscosity and zero bulk viscosity,
        // rho^(-1) div(tau) = (mu/rho) [laplacian(u) + grad(div(u))/3].
        for (std::size_t i = 0; i < total_; ++i)
            kinematic_viscosity_[i] = options_.shear_viscosity * std::exp(-h_[i]);
        for (int c = 0; c < 3; ++c) {
            for (std::size_t i = 0; i < total_; ++i) {
                const auto& m = modes_[i];
                const Vec3 k{m.kx, m.ky, m.kz};
                const Complex longitudinal = k[0] * u[0][i] + k[1] * u[1][i] + k[2] * u[2][i];
                curl_[i] = -dot(k, k) * u[c][i] - (k[c] / 3.0) * longitudinal;
            }
            fft_.inverse(curl_, product_);
            for (std::size_t i = 0; i < total_; ++i) product_[i] *= kinematic_viscosity_[i];
            fft_.forward(product_, curl_);
            rhs_[c][0] += curl_[0];
            for (std::size_t i = 1; i < total_; ++i)
                if (modes_[i].inverse_norm_squared > 0.0) rhs_[c][i] += curl_[i];
        }
    }

    static std::array<double, 4> cubic_weights(double t) {
        const double tt = t * t, ttt = tt * t;
        return {-0.5*t + tt - 0.5*ttt, 1.0 - 2.5*tt + 1.5*ttt, 0.5*t + 2.0*tt - 1.5*ttt, -0.5*tt + 0.5*ttt};
    }

    Vec3 interpolate_velocity(const Vec3& position) const {
        return interpolate_field(position, velocity_);
    }

    Vec3 interpolate_field(const Vec3& position, const Field& field, double* h = nullptr) const {
        std::array<int, 3> lower;
        std::array<std::array<double, 4>, 3> weights;
        for (int c = 0; c < 3; ++c) {
            const double cell = (position[c] - origin) / dx_;
            lower[c] = static_cast<int>(std::floor(cell));
            weights[c] = cubic_weights(cell - lower[c]);
        }
        Vec3 result{};
        const int mask = n_ - 1;
        for (int dz = 0; dz < 4; ++dz)
            for (int dy = 0; dy < 4; ++dy)
                for (int dx = 0; dx < 4; ++dx) {
                    const auto i = index((lower[0] + dx - 1) & mask,
                                         (lower[1] + dy - 1) & mask,
                                         (lower[2] + dz - 1) & mask);
                    const double weight = weights[0][dx] * weights[1][dy] * weights[2][dz];
                    for (int c = 0; c < 3; ++c) result[c] += weight * field[c][i];
                    if (h) *h += weight * h_[i];
                }
        return result;
    }

    void advance(double dt) {
        // SSP-RK3 for the fluid field and all passive particles.
        evaluate_rhs(current_, log_density_);
        for (int c = 0; c < 3; ++c)
            for (std::size_t i = 0; i < total_; ++i)
                stage_[c][i] = current_[c][i] + dt * rhs_[c][i];
        for (std::size_t i = 0; i < log_density_.size(); ++i)
            log_density_stage_[i] = log_density_[i] + dt * log_density_rhs_[i];
        for (std::size_t i = 0; i < markers_.size(); ++i) {
            const auto u = interpolate_velocity(markers_[i]);
            for (int c = 0; c < 3; ++c) marker_stage_[i][c] = markers_[i][c] + dt * u[c];
        }
        evaluate_fields(stage_, log_density_stage_);
        evaluate_rhs(stage_, log_density_stage_);
        for (int c = 0; c < 3; ++c)
            for (std::size_t i = 0; i < total_; ++i)
                stage_[c][i] = 0.75 * current_[c][i] + 0.25 * (stage_[c][i] + dt * rhs_[c][i]);
        for (std::size_t i = 0; i < log_density_.size(); ++i)
            log_density_stage_[i] = 0.75 * log_density_[i] + 0.25 * (log_density_stage_[i] + dt * log_density_rhs_[i]);
        for (std::size_t i = 0; i < markers_.size(); ++i) {
            const auto u = interpolate_velocity(marker_stage_[i]);
            for (int c = 0; c < 3; ++c)
                marker_stage_[i][c] = 0.75 * markers_[i][c] + 0.25 * (marker_stage_[i][c] + dt * u[c]);
        }
        evaluate_fields(stage_, log_density_stage_);
        evaluate_rhs(stage_, log_density_stage_);
        for (int c = 0; c < 3; ++c)
            for (std::size_t i = 0; i < total_; ++i)
                current_[c][i] = (current_[c][i] + 2.0 * (stage_[c][i] + dt * rhs_[c][i])) / 3.0;
        for (std::size_t i = 0; i < log_density_.size(); ++i)
            log_density_[i] = (log_density_[i] + 2.0 * (log_density_stage_[i] + dt * log_density_rhs_[i])) / 3.0;
        for (std::size_t i = 0; i < markers_.size(); ++i) {
            const auto u = interpolate_velocity(marker_stage_[i]);
            for (int c = 0; c < 3; ++c)
                markers_[i][c] = (markers_[i][c] + 2.0 * (marker_stage_[i][c] + dt * u[c])) / 3.0;
        }
    }

    std::filesystem::path frame_path(const std::string& prefix, int frame) const {
        std::ostringstream name;
        name << prefix << std::setfill('0') << std::setw(4) << frame << ".f32";
        return options_.output / name.str();
    }

    static void write_floats(const std::filesystem::path& path, const std::vector<float>& data) {
        static_assert(sizeof(float) == 4, "This format requires 32-bit floats.");
        std::ofstream stream(path, std::ios::binary);
        if (!stream) throw std::runtime_error("Cannot write " + path.string());
        const std::uint16_t byte_order = 1;
        if (*reinterpret_cast<const unsigned char*>(&byte_order) == 1) {
            stream.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
        } else {
            for (float f : data) {
                std::uint32_t bits;
                std::memcpy(&bits, &f, sizeof(bits));
                for (unsigned shift = 0; shift < 32; shift += 8)
                    stream.put(static_cast<char>((bits >> shift) & 255));
            }
        }
        if (!stream) throw std::runtime_error("Incomplete write: " + path.string());
    }

    Diagnostics write_snapshot(int frame) {
        Diagnostics d;
        std::vector<float> magnitude(total_), density(h_.size()), q(h_.size());
        double high_modes = 0.0, all_modes = 0.0;
        const double high_band = 2.0 * pi / box * (3 * ((n_ - 1) / 3) / 4);
        const double pressure_coefficient = options_.compressible
            ? options_.sound_speed * options_.sound_speed / options_.gamma : 0.0;
        const double internal_energy_scale = options_.compressible
            ? pressure_coefficient / (options_.gamma - 1.0) : 0.0;
        d.density_min = options_.compressible ? std::exp(h_.front()) : 0.0;
        for (std::size_t i = 0; i < total_; ++i) {
            double u2 = 0.0, w2 = 0.0, helicity = 0.0;
            for (int c = 0; c < 3; ++c) {
                u2 += velocity_[c][i] * velocity_[c][i];
                w2 += vorticity_[c][i] * vorticity_[c][i];
                helicity += velocity_[c][i] * vorticity_[c][i];
            }
            const auto& m = modes_[i];
            const double divergence_power =
                std::norm(m.kx * current_[0][i] + m.ky * current_[1][i] + m.kz * current_[2][i]);
            d.divergence_rms += divergence_power;
            if (options_.shear_viscosity > 0.0) {
                const double velocity_power =
                    std::norm(current_[0][i]) + std::norm(current_[1][i]) + std::norm(current_[2][i]);
                const double k_squared = m.kx * m.kx + m.ky * m.ky + m.kz * m.kz;
                d.viscous_dissipation += k_squared * velocity_power + divergence_power / 3.0;
            }
            if (options_.compressible) {
                const double rho = std::exp(h_[i]);
                const double kinetic = 0.5 * rho * u2;
                const double internal = internal_energy_scale * std::exp(options_.gamma * h_[i]);
                d.energy += kinetic;
                d.mass += rho;
                d.total_energy += kinetic + internal;
                // Remove the uniform-state internal energy and its linear term in rho.
                d.perturbation_energy += kinetic + internal_energy_scale *
                    (std::expm1(options_.gamma * h_[i]) - options_.gamma * std::expm1(h_[i]));
                d.density_min = std::min(d.density_min, rho);
                d.density_max = std::max(d.density_max, rho);
                d.max_mach = std::max(d.max_mach, std::sqrt(u2) / sound_speed(h_[i]));
                density[i] = static_cast<float>(rho);
                q[i] = static_cast<float>(std::sqrt(w2) / rho);

                const double power = std::norm(current_[0][i]) + std::norm(current_[1][i]) +
                    std::norm(current_[2][i]) + options_.sound_speed * options_.sound_speed * std::norm(log_density_[i]);
                all_modes += power;
                if (std::max({std::abs(m.kx), std::abs(m.ky), std::abs(m.kz)}) > high_band) high_modes += power;
            } else {
                d.energy += u2;
            }
            d.helicity += helicity;
            d.enstrophy += w2;
            const double abs_vorticity = std::sqrt(w2);
            d.max_vorticity = std::max(d.max_vorticity, abs_vorticity);
            magnitude[i] = static_cast<float>(abs_vorticity);
        }
        const double dv = dx_ * dx_ * dx_;
        d.energy *= options_.compressible ? dv : 0.5 * dv;
        if (options_.compressible) {
            d.mass *= dv;
            d.total_energy *= dv;
            d.perturbation_energy *= dv;
            // Parseval's identity for the unnormalized forward transform.
            d.viscous_dissipation *= options_.shear_viscosity * dv / total_;
            if (all_modes > 0.0) d.high_mode_fraction = high_modes / all_modes;
            write_floats(frame_path("density_", frame), density);
            write_floats(frame_path("q_", frame), q);
        }
        d.helicity *= dv;
        d.enstrophy *= 0.5 * dv;
        d.divergence_rms = std::sqrt(d.divergence_rms) / static_cast<double>(total_);

        if (options_.flow == "abc") {
            double error = 0.0, exact_norm = 0.0;
            for (int z = 0; z < n_; ++z)
                for (int y = 0; y < n_; ++y)
                    for (int x = 0; x < n_; ++x) {
                        const auto exact = abc_velocity(x, y, z);
                        for (int c = 0; c < 3; ++c) {
                            const double difference = exact[c] - velocity_[c][index(x, y, z)];
                            error += difference * difference;
                            exact_norm += exact[c] * exact[c];
                        }
                    }
            d.abc_relative_l2 = std::sqrt(error / exact_norm);
        }

        write_floats(frame_path("vort_", frame), magnitude);
        if (options_.vorticity_vectors) {
            std::vector<float> omega(3 * total_);
            for (std::size_t i = 0; i < total_; ++i)
                for (std::size_t component = 0; component < vorticity_.size(); ++component)
                    omega[3 * i + component] = static_cast<float>(vorticity_[component][i]);
            write_floats(frame_path("omega_", frame), omega);
        }
        if (!markers_.empty()) {
            const auto center_count = rings_.size() * marker_points;
            const auto probe_end = center_count + rings_.size() * probes_per_ring;
            write_particle_positions(frame_path("centers_", frame), 0, center_count);
            write_particle_positions(frame_path("probes_", frame), center_count, probe_end);
            if (options_.material_skin)
                write_particle_positions(frame_path("skin_", frame), probe_end, skin_end_);
        }
        return d;
    }

    void write_cauchy_probes(std::ostream& out, int frame, double time) const {
        for (std::size_t i = 0; i < cauchy_probes_.size(); ++i) {
            const auto& probe = cauchy_probes_[i];
            const Vec3& position = markers_[probe.center];
            double h = 0.0;
            const Vec3 omega = interpolate_field(position, vorticity_, &h);
            const double rho = std::exp(h);
            const Vec3& minus = markers_[probe.minus];
            const Vec3& plus = markers_[probe.plus];
            Vec3 q, cauchy, difference;
            for (int c = 0; c < 3; ++c) {
                q[c] = omega[c] / rho;
                // Centered directional difference of the material flow map along q(0).
                cauchy[c] = probe.initial_magnitude * (plus[c] - minus[c]) / (2.0 * probe_offset);
                difference[c] = q[c] - cauchy[c];
            }
            const double relative_error = std::sqrt(dot(difference, difference) / dot(q, q));
            out << frame << ',' << time << ',' << i << ',' << probe.center / marker_points << ','
                << probe.center % marker_points;
            for (const double coordinate : position) out << ',' << coordinate;
            out << ',' << rho;
            for (const double component : omega) out << ',' << component;
            for (const double component : q) out << ',' << component;
            for (const double component : cauchy) out << ',' << component;
            out << ',' << relative_error << '\n';
        }
    }

    void write_particle_positions(const std::filesystem::path& path, std::size_t begin,
                                  std::size_t end) const {
        std::vector<float> points;
        points.reserve((end - begin) * 3);
        for (std::size_t i = begin; i < end; ++i)
            for (double coordinate : markers_[i]) points.push_back(static_cast<float>(coordinate));
        write_floats(path, points);
    }

    void write_metadata() const {
        std::ofstream out(options_.output / "metadata.json");
        if (!out) throw std::runtime_error("Cannot open metadata.json.");
        out << std::setprecision(16)
            << "{\n"
            << "  \"case\": \"" << options_.flow << "\",\n"
            << "  \"grid\": " << n_ << ",\n"
            << "  \"origin\": [" << origin << ", " << origin << ", " << origin << "],\n"
            << "  \"box_length\": " << box << ",\n"
            << "  \"spacing\": " << dx_ << ",\n"
            << "  \"frames\": " << options_.frames << ",\n"
            << "  \"end_time\": " << options_.end_time << ",\n"
            << "  \"cfl\": " << options_.cfl << ",\n"
            << "  \"core_sigma\": " << options_.sigma << ",\n"
            << "  \"circulation\": " << circulation << ",\n"
            << "  \"ring_radius\": 1,\n"
            << "  \"marker_points\": " << marker_points << ",\n"
            << "  \"ring_count\": " << rings_.size() << ",\n"
            << "  \"probe_count\": " << (rings_.empty() ? 0 : probes_per_ring) << ",\n"
            << "  \"vorticity_layout\": \"little-endian float32 [z,y,x]\",\n"
            << "  \"marker_layout\": \"little-endian float32 [ring,point,xyz], unwrapped Lagrangian positions\",\n"
            << "  \"probe_layout\": \"little-endian float32 [ring,probe,xyz], unwrapped passive positions near each tube\"";
        if (options_.flow == "tilted-hopf")
            out << ",\n  \"ring_tilt_degrees\": " << options_.ring_tilt_degrees
                << ",\n  \"ring_center_offset\": " << options_.ring_center_offset;
        if (options_.vorticity_vectors)
            out << ",\n  \"vorticity_vector_layout\": \"omega_*.f32, little-endian float32 [z,y,x,component], xyz components\"";
        if (options_.material_skin)
            out << ",\n  \"skin_sections\": " << options_.skin_sections
                << ",\n  \"skin_azimuths\": " << options_.skin_azimuths
                << ",\n  \"skin_radius\": " << skin_radius()
                << ",\n  \"skin_layout\": \"little-endian float32 [ring,section,azimuth,xyz], unwrapped material positions; section and azimuth wrap\"";
        if (options_.compressible) {
            out << ",\n  \"model\": \""
                << (options_.shear_viscosity > 0.0 ? "barotropic_compressible_navier_stokes"
                                                  : "barotropic_compressible_euler") << "\""
                << ",\n  \"gamma\": " << options_.gamma
                << ",\n  \"sound_speed_ref\": " << options_.sound_speed
                << ",\n  \"density_amplitude\": " << options_.density_amplitude
                << ",\n  \"density_layout\": \"little-endian float32 [z,y,x], rho\""
                << ",\n  \"q_layout\": \"little-endian float32 [z,y,x], |omega|/rho\""
                << ",\n  \"cauchy_probe_count\": " << cauchy_probes_.size()
                << ",\n  \"cauchy_probe_offset\": " << probe_offset;
            if (options_.shear_viscosity > 0.0)
                out << ",\n  \"shear_viscosity\": " << options_.shear_viscosity
                    << ",\n  \"bulk_viscosity\": 0"
                    << ",\n  \"cauchy_probe_reference\": \"inviscid frozen-in predictor\"";
        }
        out << "\n}\n";
    }
};
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "hopf_euler [--grid 64] [--frames 61] [--end-time 7] [--output run]"
                      << " [--core-sigma 0.22] [--cfl 0.45] [--case hopf|tilted-hopf|single|abc] [--ring-tilt 10] [--ring-center-offset 0.7]"
                      << " [--material-skin] [--vorticity-vectors]"
                      << " [--skin-sections 128] [--skin-azimuths 16] [--skin-radius 0.85*core-sigma]"
                      << "\n  [--compressible] [--gamma 1.4] [--sound-speed 2] [--density-amplitude 0.04]"
                      << " [--shear-viscosity 0]\n";
            return 0;
        }
        EulerSolver solver(parse_options(argc, argv));
        solver.run();
    } catch (const std::exception& error) {
        std::cerr << "hopf_euler: " << error.what() << '\n';
        return 1;
    }
}
