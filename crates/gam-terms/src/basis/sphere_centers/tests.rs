use super::*;
use ndarray::array;

/// The centers, in an order that doesn't depend on the order of the rows.
fn sorted_centers(data: &Array2<f64>, num_centers: usize) -> Result<Vec<[f64; 2]>, String> {
    let centers = select_spherical_farthest_point_centers(data.view(), num_centers, false)
        .map_err(|error| error.to_string())?;
    let mut centers: Vec<[f64; 2]> = centers.outer_iter().map(|row| [row[0], row[1]]).collect();
    centers.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    Ok(centers)
}

/// The result is the same for the rows in any order.
fn in_every_order(data: &Array2<f64>, num_centers: usize) -> Result<Vec<[f64; 2]>, String> {
    let n = data.nrows();
    let expected = sorted_centers(data, num_centers);
    let orders: [Vec<usize>; 3] = [
        (0..n).rev().collect(),
        (0..5).flat_map(|start| (start..n).step_by(5)).collect(),
        (0..n).map(|row| (row + n / 2) % n).collect(),
    ];
    for order in orders {
        let found = sorted_centers(&data.select(Axis(0), &order), num_centers);
        assert_eq!(found, expected, "{num_centers} centers of the rows {order:?}");
    }
    expected
}

/// The equator has the first center, once for its two rows. The poles are alike then.
fn equator_and_poles() -> Array2<f64> {
    array![[0.0, 0.0], [0.0, 0.0], [90.0, 0.0], [-90.0, 0.0]]
}

#[test]
fn places_that_are_alike_become_centers_together_or_not_at_all() {
    let all = in_every_order(&equator_and_poles(), 3).expect("three centers");
    assert_eq!(all, [[-90.0, 0.0], [0.0, 0.0], [90.0, 0.0]]);
    for (data, num_centers) in
        [(equator_and_poles(), 2), (array![[90.0, 0.0], [-90.0, 0.0]], 1)]
    {
        let refused = in_every_order(&data, num_centers).expect_err("a choice between the poles");
        assert!(refused.contains(&format!("take centers={}", num_centers + 1)), "{refused}");
    }
    // Two parallels of six points each, where every step is a tie.
    let rings = Array2::from_shape_fn((12, 2), |(row, column)| match column {
        0 => [-30.0, 30.0][row / 6],
        _ => -180.0 + 60.0 * (row % 6) as f64,
    });
    let fits = |num_centers: &usize| in_every_order(&rings, *num_centers).is_ok();
    assert!((2..=12).filter(fits).collect::<Vec<usize>>().contains(&12));
}

#[test]
fn a_lattice_fills_up_what_the_data_leave_open() {
    let data = array![
        [10.0, 20.0],
        [10.0, 20.0],
        [-45.0, 100.0],
        [60.0, -30.0],
        [-45.0, 100.0],
        [0.0, 170.0]
    ];
    let centers = in_every_order(&data, 12).expect("twelve centers");
    assert_eq!(centers.len(), 12);
    for place in data.outer_iter() {
        assert!(centers.iter().any(|center| center[..] == [place[0], place[1]]), "{place}");
    }
    let unit = |[lat, lon]: [f64; 2]| direction(lat.to_radians(), lon.to_radians());
    for (row, &a) in centers.iter().enumerate() {
        assert!(centers[..row].iter().all(|&b| dot(&unit(a), &unit(b)) < SAME_PLACE), "{a:?}");
    }
}

/// Without a symmetry no profile is sorted, however many rows there are. On a grid the parallels
/// are symmetric, and there are still fewer profiles than centers.
#[test]
fn profiles_are_sorted_only_between_rows_that_are_alike() {
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut draw = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let cloud = Array2::from_shape_fn((8_000, 2), |(_, column)| match column {
        0 => (1.0 - 2.0 * draw()).asin().to_degrees(),
        _ => 360.0 * draw() - 180.0,
    });
    let grid = Array2::from_shape_fn((25_600, 2), |(row, column)| match column {
        0 => -85.0 + 170.0 * (row / 160) as f64 / 159.0,
        _ => -180.0 + 360.0 * (row % 160) as f64 / 159.0,
    });
    for num_centers in [40, 200] {
        let (rows, profiles) = farthest_rows(cloud.view(), num_centers, false).expect("centers");
        assert_eq!((rows.len(), profiles), (num_centers, 0));
        let (rows, profiles) = farthest_rows(grid.view(), num_centers, false).expect("centers");
        assert_eq!(rows.len(), num_centers);
        assert!(profiles < num_centers, "{profiles} profiles for {num_centers} centers");
    }
    let (_, profiles) = farthest_rows(equator_and_poles().view(), 3, false).expect("centers");
    assert!(profiles > 0);
}
