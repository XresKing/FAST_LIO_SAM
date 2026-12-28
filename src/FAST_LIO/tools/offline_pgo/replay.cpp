// Reconstruct the logged graph, not registration/candidate selection or the LIO.
// Keep this diagnostic program independent of the online implementation.
#include "graph_io.hpp"
#include "recovery.hpp"
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/AttitudeFactor.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using namespace offline_pgo;

gtsam::Values batchOptimize(const gtsam::NonlinearFactorGraph& graph, const gtsam::Values& initial,
                            const std::filesystem::path& file)
{
    gtsam::LevenbergMarquardtParams params;
    params.maxIterations = 300;
    params.relativeErrorTol = 1e-10;
    params.absoluteErrorTol = 1e-10;
    gtsam::LevenbergMarquardtOptimizer optimizer(graph, initial, params);
    const double before = graph.error(initial);
    const auto result = optimizer.optimize();
    const double after = graph.error(result);
    if(!std::isfinite(after) || after > before + 1e-8)
        throw std::runtime_error("Batch optimizer failed to reduce finite cost");
    // A second solve checks whether the stopping condition hid further progress.
    gtsam::LevenbergMarquardtOptimizer check(graph, result, params);
    const auto checked = check.optimize();
    auto out = output(file);
    out << "initial_cost,first_cost,check_cost,first_iterations,check_iterations,max_iterations,relative_tol,absolute_tol\n"
        << before << ',' << after << ',' << graph.error(checked) << ',' << optimizer.iterations()
        << ',' << check.iterations() << ",300,1e-10,1e-10\n";
    return checked;
}
}

int main(int argc, char** argv)
{
    try
    {
        if(argc < 3)
            throw std::runtime_error("Usage: offline_pgo_replay RUN OUTPUT [GRAVITY_OVERRIDES_CSV | "
                "--recovery-edges off|on [--measurements CSV] [--reference CSV]]");
        std::string recovery_mode;
        std::filesystem::path measurements, reference;
        const bool gravity_overrides = argc == 4 && std::string(argv[3]).rfind("--", 0) != 0;
        if(argc > 3 && !gravity_overrides)
        {
            if(argc < 5 || std::string(argv[3]) != "--recovery-edges")
                throw std::runtime_error("Expected --recovery-edges off|on");
            recovery_mode = argv[4];
            if(recovery_mode != "off" && recovery_mode != "on")
                throw std::runtime_error("Expected --recovery-edges off|on");
            for(int i = 5; i < argc; i += 2)
            {
                if(i + 1 == argc || !*argv[i + 1]) throw std::runtime_error("Missing recovery CSV path");
                const std::string flag = argv[i];
                if(flag == "--measurements" && measurements.empty() && recovery_mode == "on")
                    measurements = std::filesystem::canonical(argv[i + 1]);
                else if(flag == "--reference" && reference.empty())
                    reference = std::filesystem::canonical(argv[i + 1]);
                else throw std::runtime_error("Unexpected or duplicate recovery option: " + flag);
            }
        }
        const std::filesystem::path run = std::filesystem::canonical(argv[1]);
        const std::filesystem::path destination = std::filesystem::absolute(argv[2]);
        const Rows frames = csv(run / "keyframes.csv");
        const Rows completion = csv(run / "pgo_final.csv");
        if(frames.empty() || completion.size() != 1 ||
           id(completion.front(), "last_successful_batch") != frames.size() ||
           id(completion.front(), "keyframes") != frames.size() ||
           id(completion.front(), "estimates") != frames.size() ||
           std::filesystem::exists(run / "pgo_errors.txt"))
            throw std::runtime_error("Requires a complete error-free run with one node per batch");
        const auto pose_rows = csv(run / "pose_factors.csv");
        const auto gravity_rows = csv(run / "gravity.csv");
        if(gravity_rows.size() != frames.size()) throw std::runtime_error("Gravity row count mismatch");
        std::map<std::size_t, std::map<std::size_t, Row>> pose_by_batch;
        std::map<std::size_t, Row> gravity_by_batch;
        std::size_t prior_count = 0, odom_count = 0, loop_count = 0;
        for(const auto& row : pose_rows)
        {
            const auto batch = id(row, "batch");
            if(batch == 0 || batch > frames.size() || id(row, "to_id") != batch - 1 ||
               id(row, "from_id") > batch - 1 ||
               !pose_by_batch[batch].emplace(id(row, "factor_index"), row).second)
                throw std::runtime_error("Invalid pose factor batch/index/endpoint");
            const auto type = row.at("type");
            prior_count += type == "prior"; odom_count += type == "odom"; loop_count += type == "loop";
        }
        if(prior_count != 1 || odom_count + 1 != frames.size() ||
           loop_count != id(completion.front(), "verified_loops"))
            throw std::runtime_error("Prior/odom/loop factor count mismatch");
        for(std::size_t i = 0; i < frames.size(); ++i)
        {
            const auto& row = frames[i];
            const auto& gravity = gravity_rows[i];
            if(id(row, "id") != i || id(row, "batch") != i + 1 || id(gravity, "id") != i ||
               id(gravity, "batch") != i + 1 || row.at("frame_id") != gravity.at("frame_id") ||
               std::abs(num(row, "t") - num(gravity, "t")) > 1e-6)
                throw std::runtime_error("Frames/gravity IDs or timestamps mismatch");
            gravity_by_batch.emplace(i + 1, gravity);
        }
        std::map<std::size_t, gtsam::Values> history;
        for(const auto& row : csv(run / "optimized_poses.csv"))
        {
            const auto batch = id(row, "batch"), node = id(row, "id");
            if(batch == 0 || batch > frames.size() || node >= batch ||
               row.at("frame_id") != frames.at(node).at("frame_id") ||
               std::abs(num(row, "t") - num(frames.at(node), "t")) > 1e-6)
                throw std::runtime_error("History join mismatch");
            history[batch].insert(symbol(node), pose(row, "map_lidar_"));
        }
        if(history.find(frames.size()) == history.end() ||
           history.at(frames.size()).size() != frames.size())
            throw std::runtime_error("Incomplete final history");
        bool strict_history = (history.size() == frames.size());
        for(const auto& item : history)
        {
            if(item.second.size() != item.first)
                throw std::runtime_error("Incomplete history batch");
        }
        std::vector<std::string> variants = {"current", "gravity_off", "gravity_1p5deg", "gravity_1deg"};
        if(!recovery_mode.empty()) variants = {"current"};
        const auto edges = measurements.empty() ? gtsam::NonlinearFactorGraph{} :
            recoveryFactors(csv(measurements), frames);
        const auto checkpoints = reference.empty() ? Rows{} : csv(reference);
        if(!checkpoints.empty())
        {
            // Validate checkpoint joins before writing results or solving either arm.
            std::ostringstream check;
            recoveryMetrics(check, checkpoints, frames, history.at(frames.size()), history.at(frames.size()));
        }
        std::map<std::string, std::map<std::size_t, double>> overrides;
        Rows override_rows;
        if(gravity_overrides)
        {
            override_rows = csv(argv[3]);
            if(override_rows.empty()) throw std::runtime_error("Empty override manifest");
            for(const auto& row : override_rows)
            {
                const std::string& name = row.at("variant");
                const auto node = id(row, "id");
                const double sigma = num(row, "sigma_deg");
                if(name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos ||
                   name == "current" || name == "gravity_off" || name == "gravity_1p5deg" || name == "gravity_1deg" ||
                   node == 0 || node >= frames.size() || id(gravity_rows.at(node), "inserted") != 1 ||
                   (sigma != 0 && (sigma < 1 || sigma > 90)))
                    throw std::runtime_error("Invalid override: only accepted non-anchor gravity nodes and sigma=0 or [1,90] allowed");
                if(overrides.count(name) == 0) variants.push_back(name);
                if(!overrides[name].emplace(node, sigma).second)
                    throw std::runtime_error("Duplicate override variant/node");
            }
        }
        // Refuse overwrite, including a previous analysis. Never touch input logs.
        if(!std::filesystem::create_directory(destination))
            throw std::runtime_error("Output directory must not already exist");
        if(!override_rows.empty())
        {
            auto copied = output(destination / "gravity_overrides.csv");
            copied << "variant,id,sigma_deg\n";
            for(const auto& row : override_rows)
                copied << row.at("variant") << ',' << row.at("id") << ',' << row.at("sigma_deg") << '\n';
        }
        auto manifest = output(destination / "replay_info.txt");
        manifest << "source=" << run.string() << "\nframes=" << frames.size()
                 << "\npose_factors=" << pose_rows.size()
                 << "\nISAM2 relinearizeThreshold=0.01 relinearizeSkip=1"
                 << "\nfixed logged measurements, loop selection, covariances and gravity directions"
                 << "\nno point clouds; no new gravity observations; no online changes"
                 << "\nbatch solver=LevenbergMarquardt; seeds=each variant replay, plus logged final for current graph"
                 << "\ncosts=0.5*sum(whitened_squared_norm); cross-weight costs are not directly comparable\n";
        manifest << "recovery_edges=" << (recovery_mode.empty() ? "off" : recovery_mode)
                 << "\nrecovery_factor_count=" << edges.size()
                 << "\nhistory_mode=" << (strict_history ? "dense" : "sparse") << '\n';
        auto comparison = output(destination / "baseline_comparison.csv");
        comparison << "batch,nodes,max_translation_m,max_rotation_deg,rms_translation_m\n";
        auto summary = output(destination / "solver_summary.csv");
        summary << "variant,method,gravity_factors,total_factors,cost\n";
        const gtsam::Values& logged_final = history.at(frames.size());
        gtsam::NonlinearFactorGraph common_graph;
        std::vector<std::string> common_types;
        for(const std::string& variant : variants)
        {
            const bool baseline = variant == "current";
            const double sigma = variant == "gravity_1p5deg" ? 1.5 : variant == "gravity_1deg" ? 1.0 : -1;
            gtsam::ISAM2Params params;
            params.relinearizeThreshold = 0.01; params.relinearizeSkip = 1;
            gtsam::ISAM2 isam(params);
            gtsam::NonlinearFactorGraph full;
            std::vector<std::string> types;
            gtsam::Values estimate;
            std::size_t original_index = 0, gravity_count = 0;
            for(std::size_t i = 0; i < frames.size(); ++i)
            {
                const std::size_t batch = i + 1;
                const auto& pg = pose_by_batch.at(batch);
                const auto& gr = gravity_by_batch.at(batch);
                const auto override_variant = overrides.find(variant);
                double local_sigma = sigma;
                bool remove_gravity = variant == "gravity_off";
                if(override_variant != overrides.end())
                {
                    const auto item = override_variant->second.find(i);
                    if(item != override_variant->second.end())
                    {
                        remove_gravity = item->second == 0;
                        if(!remove_gravity) local_sigma = item->second;
                    }
                }
                std::map<std::size_t, std::pair<gtsam::NonlinearFactor::shared_ptr, std::string>> ordered;
                for(const auto& item : pg)
                    ordered.emplace(item.first, std::make_pair(poseFactor(item.second), item.second.at("type")));
                const std::size_t expected = pg.size() + (id(gr, "inserted") ? 1 : 0);
                if(id(gr, "inserted"))
                {
                    // Online order: prior/odom, gravity (if accepted), loop.
                    if(!ordered.emplace(original_index + 1, std::make_pair(
                        gravityFactor(gr, local_sigma), "gravity")).second)
                        throw std::runtime_error("Cannot reconstruct gravity factor index");
                }
                gtsam::NonlinearFactorGraph delta;
                for(std::size_t n = 0; n < expected; ++n)
                {
                    const auto& item = ordered.at(original_index++);
                    if(remove_gravity && item.second == "gravity") continue;
                    delta.push_back(item.first); full.push_back(item.first); types.push_back(item.second);
                    gravity_count += item.second == "gravity";
                }
                gtsam::Pose3 initial = pose(frames[i], "odom_lidar_");
                if(i > 0)
                    initial = estimate.at<gtsam::Pose3>(symbol(i - 1)).compose(
                        pose(frames[i - 1], "odom_lidar_").between(initial));
                gtsam::Values new_value;
                new_value.insert(symbol(i), initial);
                isam.update(delta, new_value);
                estimate = isam.calculateEstimate();
                if(baseline && history.count(batch))
                {
                    double mt = 0, mr = 0, sum = 0;
                    for(std::size_t j = 0; j <= i; ++j)
                    {
                        const auto& a = estimate.at<gtsam::Pose3>(symbol(j));
                        const auto& b = history.at(batch).at<gtsam::Pose3>(symbol(j));
                        double t = (a.translation() - b.translation()).norm();
                        double r = gtsam::Rot3::Logmap(a.rotation().between(b.rotation())).norm() * rad2deg;
                        mt = std::max(mt, t); mr = std::max(mr, r); sum += t*t;
                    }
                    comparison << batch << ',' << batch << ',' << mt << ',' << mr << ',' << std::sqrt(sum/batch) << '\n';
                    if(mt > 1e-4 || mr > 1e-4)
                        throw std::runtime_error("Baseline reproduction exceeded 1e-4 m/deg; aborting comparisons");
                }
            }
            if(!recovery_mode.empty())
            {
                // The two batch solves share the reproduced baseline seed, not each other's outputs.
                const auto off = batchOptimize(full, estimate, destination / "off_convergence.csv");
                auto on = off;
                if(!edges.empty())
                {
                    auto extended = full;
                    extended.push_back(edges);
                    on = batchOptimize(extended, estimate, destination / "on_convergence.csv");
                }
                if(!measurements.empty()) std::filesystem::copy_file(measurements, destination / "measurements.csv");
                if(!reference.empty()) std::filesystem::copy_file(reference, destination / "reference.csv");
                auto metrics = output(destination / "recovery_metrics.csv");
                recoveryMetrics(metrics, checkpoints, frames, off, on);
                manifest << "recovery_comparison=" << (recovery_mode == "off" ? "disabled" :
                    edges.empty() ? "no_approved_measurement" : "evaluated") << '\n';
                auto done = output(destination / "COMPLETE.txt");
                done << "Offline recovery comparison complete; baseline matched all recorded batches.\n";
                return 0;
            }
            const auto base = destination / variant;
            std::filesystem::create_directory(base);
            if(baseline) { common_graph = full; common_types = types; }
            savePoses(base / "incremental_poses.csv", frames, estimate);
            saveCosts(base / "incremental_costs.csv", full, types, estimate);
            saveCosts(base / "incremental_common_costs.csv", common_graph, common_types, estimate);
            summary << variant << ",incremental," << gravity_count << ',' << full.size() << ',' << full.error(estimate) << '\n';
            const auto optimized = batchOptimize(full, estimate, base / "batch_convergence.csv");
            savePoses(base / "batch_poses.csv", frames, optimized);
            saveCosts(base / "batch_costs.csv", full, types, optimized);
            saveCosts(base / "batch_common_costs.csv", common_graph, common_types, optimized);
            summary << variant << ",batch," << gravity_count << ',' << full.size() << ',' << full.error(optimized) << '\n';
            if(baseline)
            {
                const auto refined = batchOptimize(full, logged_final, base / "logged_seed_convergence.csv");
                savePoses(base / "logged_seed_poses.csv", frames, refined);
                saveCosts(base / "logged_seed_costs.csv", full, types, refined);
                summary << variant << ",logged_seed_batch," << gravity_count << ',' << full.size() << ',' << full.error(refined) << '\n';
                savePoses(destination / "logged_final_poses.csv", frames, logged_final);
                saveCosts(destination / "logged_final_costs.csv", full, types, logged_final);
            }
            std::cout << variant << ": factors=" << full.size() << " gravity=" << gravity_count
                      << " incremental_cost=" << full.error(estimate) << " batch_cost=" << full.error(optimized) << std::endl;
        }
        auto done = output(destination / "COMPLETE.txt");
        done << "All variants completed; baseline matched every recorded optimization batch.\n";
        return 0;
    }
    catch(const std::exception& error)
    {
        std::cerr << "offline_pgo_replay: " << error.what() << '\n';
        return 1;
    }
}