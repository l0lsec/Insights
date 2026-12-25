// Speaks a text file into a WAV and prints when each word starts, from the
// synthesizer's own marks. The studio gates use it as speech with known word times.
import AVFoundation
import Foundation

final class Listener: NSObject, AVSpeechSynthesizerDelegate {
    var finished = false
    func speechSynthesizer(_ s: AVSpeechSynthesizer, didFinish u: AVSpeechUtterance) { finished = true }
}

let arguments = CommandLine.arguments
let text = try! String(contentsOfFile: arguments[1], encoding: .utf8)
let words = text as NSString
let voice = AVSpeechUtterance(string: text)
if arguments.count > 3 { voice.voice = AVSpeechSynthesisVoice(identifier: arguments[3]) }
let synthesizer = AVSpeechSynthesizer(), listener = Listener()
synthesizer.delegate = listener
var file: AVAudioFile?
var marks: [[String: Any]] = []
var frames: Int64 = 0
var bytesPerSecond = 1.0
var heard = Date()
synthesizer.write(voice, toBufferCallback: { buffer in
    guard let sound = buffer as? AVAudioPCMBuffer, sound.frameLength > 0 else { return }
    heard = Date()
    let format = sound.format
    if file == nil {
        file = try! AVAudioFile(forWriting: URL(fileURLWithPath: arguments[2]), settings: format.settings,
                                commonFormat: format.commonFormat, interleaved: format.isInterleaved)
        bytesPerSecond = Double(format.streamDescription.pointee.mBitsPerChannel / 8) * format.sampleRate
    }
    try! file!.write(from: sound)
    frames += Int64(sound.frameLength)
}, toMarkerCallback: { found in
    for mark in found where mark.mark == .word {
        marks.append(["word": words.substring(with: mark.textRange), "byte": mark.byteSampleOffset])
    }
})
let limit = Date().addingTimeInterval(30)
while !(listener.finished || (frames > 0 && Date().timeIntervalSince(heard) > 3)) && Date() < limit {
    RunLoop.main.run(until: Date().addingTimeInterval(0.02))
}
let timed = marks.map { ["word": $0["word"]!, "at": Double($0["byte"] as! Int) / bytesPerSecond] }
print(String(data: try! JSONSerialization.data(withJSONObject: timed), encoding: .utf8)!)
