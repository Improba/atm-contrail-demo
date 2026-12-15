// Sector-counting kernel for atm_contrail_demo.
//
// Input: the waypoints of many flights, flattened into three parallel arrays
// sorted by (flight, time):
//   flight  - integer flight index
//   sector  - sector id of the waypoint, or -1 when outside the sector volume
//   time    - time in minutes (float64, any common origin)
//
// Output: for every (sector, time bin) that was visited, two figures:
//   entries       - number of flights that entered the sector during the bin.
//                   A flight entering = its sector differs from the sector of
//                   its previous waypoint (the first waypoint of a flight
//                   counts as an entry when it is inside a sector).
//   occupancy_min - flight-minutes spent in the sector. The interval between a
//                   waypoint and the next one of the same flight is credited
//                   to the earlier sector and split across the bins it overlaps.
//
// The NumPy reference implementation in sectors.py follows exactly the same
// rules, and the test-suite checks that both give identical results.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace py = pybind11;

namespace {

// Key of one output cell: a sector during a time bin.
struct CellKey {
    std::int64_t sector;
    std::int64_t bin;
    bool operator==(const CellKey& o) const { return sector == o.sector && bin == o.bin; }
};

struct CellKeyHash {
    std::size_t operator()(const CellKey& k) const noexcept {
        // Mix both 64-bit values (boost::hash_combine style).
        std::size_t h = std::hash<std::int64_t>{}(k.sector);
        h ^= std::hash<std::int64_t>{}(k.bin) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct CellValue {
    std::int64_t entries = 0;
    double occupancy_min = 0.0;
};

using Cells = std::unordered_map<CellKey, CellValue, CellKeyHash>;

template <typename T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

// One pass over waypoints and crossed time boundaries.
Cells accumulate(const std::int64_t* flight, const std::int64_t* sector, const double* time,
                 std::size_t n, double bin_minutes) {
    Cells cells;
    cells.reserve(n / 8 + 16);

    for (std::size_t i = 0; i < n; ++i) {
        if (sector[i] < 0) continue;  // outside the volume: nothing to count

        const CellKey key{sector[i], static_cast<std::int64_t>(std::floor(time[i] / bin_minutes))};
        CellValue& cell = cells[key];  // creates the cell on first visit

        // Entry: first waypoint of the flight, or the sector changed.
        const bool first_of_flight = (i == 0) || flight[i - 1] != flight[i];
        if (first_of_flight || sector[i - 1] != sector[i]) ++cell.entries;

        if (i + 1 == n || flight[i + 1] != flight[i]) continue;
        const double stop = time[i + 1];
        const double boundary = (key.bin + 1) * bin_minutes;
        cell.occupancy_min += std::min(stop, boundary) - time[i];
        if (stop <= boundary) continue;

        // [start, stop) contributes no time to a bin beginning at stop.
        const auto end = static_cast<std::int64_t>(std::ceil(stop / bin_minutes));
        for (auto bin = key.bin + 1; bin < end; ++bin) {
            cells[{sector[i], bin}].occupancy_min += std::min(stop - bin * bin_minutes, bin_minutes);
        }
    }
    return cells;
}

// Turn the hash map into four arrays sorted by (sector, bin).
py::tuple to_arrays(const Cells& cells) {
    std::vector<std::pair<CellKey, CellValue>> rows(cells.begin(), cells.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
        return std::tie(a.first.sector, a.first.bin) < std::tie(b.first.sector, b.first.bin);
    });

    const auto m = static_cast<py::ssize_t>(rows.size());
    py::array_t<std::int64_t> sectors(m), bins(m), entries(m);
    py::array_t<double> occupancy(m);
    auto s = sectors.mutable_unchecked<1>();
    auto b = bins.mutable_unchecked<1>();
    auto e = entries.mutable_unchecked<1>();
    auto o = occupancy.mutable_unchecked<1>();
    for (py::ssize_t i = 0; i < m; ++i) {
        s(i) = rows[i].first.sector;
        b(i) = rows[i].first.bin;
        e(i) = rows[i].second.entries;
        o(i) = rows[i].second.occupancy_min;
    }
    return py::make_tuple(sectors, bins, entries, occupancy);
}

py::tuple count_sector_load(const Array<std::int64_t>& flight, const Array<std::int64_t>& sector,
                            const Array<double>& time, double bin_minutes) {
    if (flight.ndim() != 1 || sector.ndim() != 1 || time.ndim() != 1)
        throw std::invalid_argument("flight, sector and time must be 1-D arrays");
    if (flight.size() != sector.size() || flight.size() != time.size())
        throw std::invalid_argument("flight, sector and time must have the same length");
    if (!std::isfinite(bin_minutes) || bin_minutes <= 0.0)
        throw std::invalid_argument("bin_minutes must be finite and positive");

    Cells cells;
    {
        py::gil_scoped_release release;  // pure C++ work: let other Python threads run
        cells = accumulate(flight.data(), sector.data(), time.data(),
                           static_cast<std::size_t>(flight.size()), bin_minutes);
    }
    return to_arrays(cells);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ kernel counting sector entries and occupancy per time bin";
    m.def("count_sector_load", &count_sector_load, py::arg("flight"), py::arg("sector"),
          py::arg("time_min"), py::arg("bin_minutes"),
          "Return (sector, bin, entries, occupancy_min) arrays sorted by (sector, bin).\n"
          "Inputs must be sorted by flight, then time.");
}
