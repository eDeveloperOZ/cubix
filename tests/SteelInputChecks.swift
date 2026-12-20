import Assets
import Foundation

@main
struct SteelInputChecks {
    struct Sample: Decodable {
        let options: SteelInput.Fields
        let expected: SteelInput.Fields?
    }

    static func main() throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: "tests/steel_options.json"))
        let samples = try JSONDecoder().decode([Sample].self, from: data)
        for sample in samples {
            do {
                let actual = try SteelInput.options(sample.options)
                precondition(actual == sample.expected, "Unexpected translation for \(sample.options)")
            } catch is SteelSceneError where sample.expected == nil {
                continue
            }
        }
        print("Steel input checks passed (\(samples.count) cases)")
    }
}
