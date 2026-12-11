//! The configuration image (PDI) of the one compute unit every hardware
//! context gets. It configures nothing: programs carry their configuration
//! in their transactions, so a single image serves all of them.

/// Bootgen's layout: a bus width detection pattern, then the image header
/// table, one image header and one partition header, each closed by a
/// checksum, then the partition's data: an empty CDO. Matches what bootgen
/// makes of it byte for byte.
pub fn empty() -> Vec<u8> {
    let checksum = |words: &mut Vec<u32>| {
        let sum = words.iter().fold(0u32, |s, &w| s.wrapping_add(w));
        words.push(!sum);
    };
    const NOP: u32 = 0x111;
    let mut cdo = vec![4, u32::from_le_bytes(*b"CDO\0"), 0x200, 1];
    checksum(&mut cdo);
    cdo.push(NOP);
    let length = cdo.len() as u32;
    cdo.resize(cdo.len().next_multiple_of(4), 0); // 16-byte aligned partitions
    let padded = cdo.len() as u32;

    const IMAGE_HEADER: u32 = 0x90;
    const PARTITION_HEADER: u32 = 0xD0;
    const DATA: u32 = 0x150;
    const ID_CODE: u32 = 0x14CA_8093;
    let mut table = vec![
        0x4_0000,
        1,
        IMAGE_HEADER / 4,
        1,
        PARTITION_HEADER / 4,
        0,
        ID_CODE,
        0,
        0,
        0,
        u32::from_le_bytes(*b"IDPP"),
        0x0020_1020, // header sizes
        0x30,        // meta header length
        0,
        0,
        0,
        0,
        1, // extended ID code
    ];
    table.resize(31, 0);
    checksum(&mut table);

    let mut name = [0u8; 16];
    name[..9].copy_from_slice(b"aie_image");
    let mut image = vec![PARTITION_HEADER / 4, 1, 0, 0];
    image.extend(
        name.chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap())),
    );
    const AIE_IMAGE_ID: u32 = 0x1C00_0000;
    image.extend([AIE_IMAGE_ID, 0, 0, 0, 0, 0, !0]);
    checksum(&mut image);

    let mut partition = vec![
        padded,
        length,
        padded,
        0,
        0,
        0,
        !0,
        !0,
        DATA / 4,
        0x0200_0006,
        1,
    ];
    partition.resize(31, 0);
    checksum(&mut partition);

    let words = [
        0xDD00_0000u32.swap_bytes(),
        0x1122_3344,
        0x5566_7788,
        0x99AA_BBCC,
    ]
    .into_iter()
    .chain(table)
    .chain(image)
    .chain(partition)
    .chain(cdo);
    words.flat_map(u32::to_le_bytes).collect()
}

#[test]
fn matches_bootgen() {
    let pdi = empty();
    let word = |offset: usize| u32::from_le_bytes(pdi[offset..offset + 4].try_into().unwrap());
    assert_eq!(pdi.len(), 368);
    // Checksums of the three headers in bootgen's image.
    assert_eq!(
        [word(0x8C), word(0xCC), word(0x14C)],
        [0x9AC12A78, 0x1D39289C, 0xFDFFFF90]
    );
}
